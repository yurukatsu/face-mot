from pathlib import Path
from typing import Dict, Any

import click
import cv2
import numpy as np
import torch
from boxmot import StrongSort
from insightface.app import FaceAnalysis
from emotiefflib.facial_analysis import EmotiEffLibRecognizer
from ultralytics import YOLO


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance between two 1D vectors."""
    a = a.reshape(-1)
    b = b.reshape(-1)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    return 1.0 - float(np.dot(a, b) / denom)


class FaceRecognizer:
    def __init__(
        self,
        detector_model: str | Path,
        reid_weights: str | Path,
        *,
        device: str = "cuda:0",
        detect_thresh: float = 0.8,
        fer_model_name: str = "enet_b0_8_best_vgaf",
        arcface_model_name: str = "buffalo_s",
    ):
        self.device = device
        self.torch_device = torch.device(device)

        self.detector = YOLO(detector_model)
        self.detector.to(self.torch_device)
        self.detect_thresh = detect_thresh

        self.tracker = StrongSort(
            reid_weights=Path(reid_weights),
            device=self.torch_device,
            half=False,
            max_age=90000,          # 3秒くらい @30fps までトラック維持
            max_cos_dist=0.4,    # ReIDマッチの閾値を少しゆるめ
            nn_budget=200,
        )

        self.arcface = FaceAnalysis(name=arcface_model_name)
        ctx_id = 0 if "cuda" in device else -1
        self.arcface.prepare(ctx_id=ctx_id, det_size=(320, 320))

        fer_device = device if "cuda" in device else "cpu"
        self.fer = EmotiEffLibRecognizer(
            model_name=fer_model_name,
            device=fer_device,
        )
        self.idx_to_emotion = self.fer.idx_to_emotion_class

        # memory for person re-identification
        # person_id -> {"embedding": np.ndarray, "last_seen": int}
        self.person_memory: Dict[int, Dict[str, Any]] = {}
        self.next_person_id: int = 1
        self.mem_timeout_frames: int = 90000     # メモリ保持フレーム数
        self.reid_threshold: float = 0.35     # ArcFace の類似度閾値

    def _match_memory(self, emb: np.ndarray) -> int | None:
        """既存メモリの中から一番近い person_id を探す。なければ None。"""
        best_pid = None
        best_dist = 999.0

        for pid, info in self.person_memory.items():
            mem_emb = info["embedding"]
            dist = cosine_distance(mem_emb, emb)
            if dist < best_dist:
                best_dist = dist
                best_pid = pid

        if best_pid is not None and best_dist < self.reid_threshold:
            return best_pid
        return None

    def _update_memory(self, pid: int, emb: np.ndarray, frame_idx: int) -> None:
        """person_id に対する埋め込みを EMA で更新し、last_seen を更新する。"""
        emb = emb.astype(np.float32)
        if pid in self.person_memory:
            prev = self.person_memory[pid]["embedding"]
            # EMA で少しずつなじませる
            updated = 0.9 * prev + 0.1 * emb
            self.person_memory[pid]["embedding"] = updated
            self.person_memory[pid]["last_seen"] = frame_idx
        else:
            self.person_memory[pid] = {
                "embedding": emb.copy(),
                "last_seen": frame_idx,
            }

    def _prune_memory(self, frame_idx: int) -> None:
        """しばらく見ていない person_id をメモリから削除。"""
        to_delete = [
            pid
            for pid, info in self.person_memory.items()
            if frame_idx - info["last_seen"] > self.mem_timeout_frames
        ]
        for pid in to_delete:
            del self.person_memory[pid]

    def track(self, frame: np.ndarray, frame_idx: int):
        """
        1フレーム分の処理:
        - YOLOで顔検出
        - ArcFaceで埋め込み抽出
        - StrongSORTでトラッキング
        - ArcFace埋め込み + 永続メモリで person_id を割り当てる
        - 表情推定して描画
        """
        res = self.detector(frame, verbose=False)[0]
        b = res.boxes

        if b is None or len(b) == 0:
            self._prune_memory(frame_idx)
            return frame, np.empty((0,)), {}

        dets = np.hstack(
            [
                b.xyxy.cpu().numpy(),
                b.conf.cpu().numpy().reshape(-1, 1),
                b.cls.cpu().numpy().reshape(-1, 1),
            ]
        )

        keep = dets[:, 4] >= self.detect_thresh
        dets = dets[keep]

        if len(dets) == 0:
            self._prune_memory(frame_idx)
            return frame, np.empty((0,)), {}

        embs_for_tracker: list[np.ndarray] = []
        for x1, y1, x2, y2, _, _ in dets.astype(int):
            face_crop = frame[y1:y2, x1:x2]
            faces = self.arcface.get(face_crop)
            if len(faces) == 0:
                embs_for_tracker.append(np.zeros(512, dtype=np.float32))
            else:
                embs_for_tracker.append(faces[0].embedding.astype(np.float32))

        embs = np.vstack(embs_for_tracker) if embs_for_tracker else np.empty((0, 512))

        tracks = self.tracker.update(dets, frame, embs=embs)

        out = frame.copy()
        # StrongSORT の track_id -> person_id マッピング（このフレームのみ）
        trackid_to_personid: Dict[int, int] = {}

        # 各トラックについて、改めて ArcFace 埋め込みを取り直してもOKだが
        # ここでは tracker に渡した embedding を reuse せず、
        # bbox から取り直す実装にしても良い（精度と速度のトレードオフ）
        for trk in tracks.astype(int):
            x1, y1, x2, y2, track_id, cls, conf = trk[:7]
            bbox = [x1, y1, x2, y2]

            # track用にもう一度 embedding を取る（安定性優先）
            face_crop = frame[y1:y2, x1:x2]
            faces = self.arcface.get(face_crop)
            if len(faces) == 0:
                # 埋め込み取れない場合はスキップ（可視化のみ）
                emb_track = np.zeros(512, dtype=np.float32)
            else:
                emb_track = faces[0].embedding.astype(np.float32)

            # 永続メモリ照合
            matched_pid = self._match_memory(emb_track)
            if matched_pid is None:
                # 新規 person_id 割り当て
                pid = self.next_person_id
                self.next_person_id += 1
            else:
                pid = matched_pid

            # メモリ更新
            self._update_memory(pid, emb_track, frame_idx)
            trackid_to_personid[track_id] = pid

            # 表情推定
            face_for_fer = frame[y1:y2, x1:x2]
            try:
                emotions, _ = self.fer.predict_emotions(face_for_fer, logits=False)
                emo_label = emotions[0]
            except Exception:
                emo_label = "UNK"

            # 描画: trackerのtrack_id ではなく person_id を表示
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                out,
                f"{emo_label} PID:{pid}",
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        # 古い person_id を prune
        self._prune_memory(frame_idx)

        return out, tracks, trackid_to_personid


@click.command()
@click.option("--source", required=True, help="Input video path")
@click.option("--stride", default=1, help="Process every N-th frame (1 = all)")
@click.option("--device", default="cuda:0", help="Device, e.g. 'cuda:0' or 'cpu'")
@click.option("--detector", default="./models/yolo/yolov12n-face.pt")
@click.option("--reid_weights", default="models/boxmot/osnet_x0_25_msmt17.pt")
@click.option("--output", "-o", default="output.mp4")
def main(
    source: str,
    stride: int,
    device: str,
    detector: str,
    reid_weights: str,
    output: str,
):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    recognizer = FaceRecognizer(
        detector_model=detector,
        reid_weights=reid_weights,
        device=device,
    )

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output, fourcc, fps, (w, h))

    frame_idx = 0
    last_out = None

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_idx % stride == 0:
            out, tracks, pid_map = recognizer.track(frame, frame_idx)
            last_out = out
        else:
            out = last_out if last_out is not None else frame

        writer.write(out)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"🎉 saved: {output}")


if __name__ == "__main__":
    main()
