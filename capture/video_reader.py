"""
Extrai frames relevantes do vídeo para processamento.

Estratégia: frame difference — só processa frames onde houve mudança
visual significativa em relação ao frame anterior. Isso evita processar
60 frames/s idênticos e reduz o tempo de processamento em ~95%.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generator

import cv2
import numpy as np


@dataclass
class VideoFrame:
    index:     int          # número do frame no vídeo
    timestamp: float        # segundos desde o início
    image:     np.ndarray


class VideoReader:
    def __init__(
        self,
        path: str,
        diff_threshold: float = 0.008,   # fração de pixels que mudaram
        min_interval_s: float = 0.1,     # ignora mudanças mais rápidas que 100ms
        sample_rate: int      = 2,       # analisa 1 de cada N frames (velocidade)
    ):
        self.path           = path
        self.diff_threshold = diff_threshold
        self.min_interval_s = min_interval_s
        self.sample_rate    = sample_rate

        cap = cv2.VideoCapture(path)
        self.fps         = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_s  = self.total_frames / self.fps
        cap.release()

        self._min_interval_frames = int(self.fps * min_interval_s)

    def frames(self) -> Generator[VideoFrame, None, None]:
        """
        Gera apenas frames com mudança visual relevante.
        Use em: for vf in reader.frames(): ...
        """
        cap          = cv2.VideoCapture(self.path)
        prev_gray    = None
        last_yielded = -self._min_interval_frames
        frame_idx    = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % self.sample_rate != 0:
                frame_idx += 1
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                diff   = cv2.absdiff(gray, prev_gray)
                change = (diff > 20).mean()   # fração de pixels alterados
                gap    = frame_idx - last_yielded

                if change >= self.diff_threshold and gap >= self._min_interval_frames:
                    yield VideoFrame(
                        index     = frame_idx,
                        timestamp = frame_idx / self.fps,
                        image     = frame,
                    )
                    last_yielded = frame_idx

            prev_gray  = gray
            frame_idx += 1

        cap.release()

    def frame_at(self, pct: float) -> VideoFrame | None:
        """Retorna o frame em determinado percentual do vídeo (0.0–1.0)."""
        cap = cv2.VideoCapture(self.path)
        idx = int(self.total_frames * max(0.0, min(1.0, pct)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return None
        return VideoFrame(index=idx, timestamp=idx / self.fps, image=frame)

    def __repr__(self) -> str:
        return (
            f"VideoReader({self.path!r}, "
            f"{self.total_frames} frames, "
            f"{self.duration_s:.1f}s @ {self.fps:.0f}fps)"
        )
