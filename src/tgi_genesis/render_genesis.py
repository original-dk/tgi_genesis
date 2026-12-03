"""In-process MP4 video writer for Genesis camera frames (PyAV primary, imageio fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Self

import numpy as np


class GenesisVideoWriter:
    """Encode RGB frames to H.264 MP4 in-process so native rendering stays isolated from ffmpeg subprocesses."""

    def __init__(self, path: str | Path, fps: int, resolution: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.resolution = resolution
        self._use_av = False
        self._container = None
        self._stream = None
        self._writer = None

    def __enter__(self) -> Self:
        try:
            import av

            self._container = av.open(str(self.path), mode="w")
            self._stream = self._container.add_stream("libx264", rate=self.fps)
            self._stream.width, self._stream.height = self.resolution
            self._stream.pix_fmt = "yuv420p"
            self._use_av = True
        except ImportError:
            import imageio.v2 as imageio

            self._writer = imageio.get_writer(str(self.path), fps=self.fps)
        return self

    def append_data(self, rgb: np.ndarray) -> None:
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        if self._use_av:
            import av

            frame = av.VideoFrame.from_ndarray(rgb_u8, format="rgb24")
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        else:
            self._writer.append_data(rgb_u8)

    def __exit__(self, *args) -> None:
        if self._use_av:
            try:
                for packet in self._stream.encode():
                    self._container.mux(packet)
            finally:
                self._container.close()
        elif self._writer is not None:
            self._writer.close()
