from pathlib import Path
from typing import Dict, Any

import click
import cv2
import numpy as np
import torch
from boxmot import StrongSort
from ultralytics import YOLO
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

# Optional import (avoid error if not using ArcFace)
try:
    from insightface.app import FaceAnalysis
except ImportError:
    FaceAnalysis = None


def cosine_distance(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    return 1 - float(np.dot(a, b) / denom)


class FaceRecognizer:
    def __init__(
        self,
        detector_model: str | Path,
        reid_weights: str | Path,
        *,
        device="cuda:0",
        detect_thresh=0.8,
        fer_model_name="enet_b0_8_best_vgaf",
        max_age=90000,
        use_arcface=False,
    ):
        self.device = device
        torch_device = torch.device(device)

        # YOLO Detector
        self.detector = YOLO(detector_model)
        self.detector.to(torch_device)
        self.detect_thresh = detect_thresh

        # StrongSORT Tracker
        self.tracker = StrongSort(
            reid_weights=Path(reid_weights),
            device=torch_device,
            half=False,
            max_age=max_age,
            nn_budget=200,
        )

        # FER
        fer_device = device if "cuda" in device else "cpu"
        self.fer = EmotiEffLibRecognizer(model_name=fer_model_name, device=fer_device)
        self.idx_to_emotion = self.fer.idx_to_emotion_class

        # ArcFace ON/OFF
        self.use_arcface = use_arcface
        if use_arcface:
            if FaceAnalysis is None:
                raise RuntimeError("ArcFace requested but insightface not installed.")
            self.arcface = FaceAnalysis(name="buffalo_s")
            ctx_id = 0 if "cuda" in device else -1
            self.arcface.prepare(ctx_id=ctx_id, det_size=(320, 320))

            self.person_memory: Dict[int, Dict[str, Any]] = {}
            self.reid_threshold = 0.35
            self.mem_timeout_frames = 90
            self.next_pid = 1
        else:
            # track_id → PID mappingだけ
            self.trackid_to_pid: Dict[int, int] = {}
            self.next_pid = 1

    # --------------- ArcFace Memory Helpers ----------------
    def _match_memory(self, emb: np.ndarray):
        best_pid = None
        best_dist = 999
        for pid, info in self.person_memory.items():
            dist = cosine_distance(info["embedding"], emb)
            if dist < best_dist:
                best_dist = dist
                best_pid = pid
        return best_pid if best_dist < self.reid_threshold else None

    def _update_memory(self, pid, emb, frame_idx):
        emb = emb.astype(np.float32)
        if pid in self.person_memory:
            prev = self.person_memory[pid]["embedding"]
            new = 0.9 * prev + 0.1 * emb
            self.person_memory[pid]["embedding"] = new
            self.person_memory[pid]["last_seen"] = frame_idx
        else:
            self.person_memory[pid] = {
                "embedding": emb.copy(),
                "last_seen": frame_idx,
            }

    def _prune_memory(self, frame_idx):
        dead = [
            pid for pid, info in self.person_memory.items()
            if frame_idx - info["last_seen"] > self.mem_timeout_frames
        ]
        for pid in dead:
            del self.person_memory[pid]

    # --------------- MAIN TRACK FUNCTION ----------------
    def track(self, frame: np.ndarray, frame_idx: int):
        res = self.detector(frame, verbose=False)[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return frame, np.empty((0,)), {}

        dets = np.hstack([
            b.xyxy.cpu().numpy(),
            b.conf.cpu().numpy().reshape(-1, 1),
            b.cls.cpu().numpy().reshape(-1, 1),
        ])
        dets = dets[dets[:, 4] >= self.detect_thresh]

        if len(dets) == 0:
            return frame, np.empty((0,)), {}

        # ---------- If ArcFace is ON ----------
        if self.use_arcface:
            embs = []
            for x1, y1, x2, y2, _, _ in dets.astype(int):
                crop = frame[y1:y2, x1:x2]
                faces = self.arcface.get(crop)
                if len(faces):
                    embs.append(faces[0].embedding.astype(np.float32))
                else:
                    embs.append(np.zeros(512, dtype=np.float32))
            embs = np.vstack(embs) if embs else np.empty((0, 512))
            tracks = self.tracker.update(dets, frame, embs=embs)
        else:
            tracks = self.tracker.update(dets, frame)

        out = frame.copy()
        pid_map = {}

        for trk in tracks.astype(int):
            x1, y1, x2, y2, tid, cls, conf = trk[:7]

            # ------ PID Assignment ------
            if self.use_arcface:
                crop = frame[y1:y2, x1:x2]
                faces = self.arcface.get(crop)
                emb = faces[0].embedding.astype(np.float32) if len(faces) else np.zeros(512)

                matched = self._match_memory(emb)
                if matched is None:
                    pid = self.next_pid
                    self.next_pid += 1
                else:
                    pid = matched

                self._update_memory(pid, emb, frame_idx)
                pid_map[tid] = pid
            else:
                if tid not in self.trackid_to_pid:
                    self.trackid_to_pid[tid] = self.next_pid
                    self.next_pid += 1
                pid = self.trackid_to_pid[tid]
                pid_map[tid] = pid

            # ------ FER ------
            face = frame[y1:y2, x1:x2]
            try:
                emotions, _ = self.fer.predict_emotions(face, logits=False)
                emo = emotions[0]
            except Exception:
                emo = "UNK"

            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                out,
                f"{emo} PID:{pid}",
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2,
            )

        if self.use_arcface:
            self._prune_memory(frame_idx)

        return out, tracks, pid_map


@click.command()
@click.option("--source", required=True)
@click.option("--stride", default=1)
@click.option("--device", default="cuda:0")
@click.option("--use_arcface", is_flag=True)
@click.option("--detector", default="./models/yolo/yolov12n-face.pt")
@click.option("--reid_weights", default="./models/boxmot/osnet_x0_25_msmt17.pt")
@click.option("--max_age", default=90000)
@click.option("--output", "-o", default="output.mp4")
def main(source, stride, device, use_arcface, detector, reid_weights, max_age, output):
    cap = cv2.VideoCapture(source)
    recognizer = FaceRecognizer(
        detector_model=detector,
        reid_weights=reid_weights,
        device=device,
        max_age=max_age,
        use_arcface=use_arcface,
    )

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    last = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            out, _, _ = recognizer.track(frame, frame_idx)
            last = out
        else:
            out = last if last is not None else frame
        writer.write(out)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"🎬 saved → {output}")


if __name__ == "__main__":
    main()
