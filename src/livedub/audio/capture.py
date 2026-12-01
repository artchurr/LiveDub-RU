"""Windows WASAPI loopback capture using the SoundCard backend."""
from __future__ import annotations

import threading
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np

try:
    import soundcard as sc
except ImportError:  # pragma: no cover - reported clearly in the UI
    sc = None


class WasapiLoopbackCapture:
    """Capture the audio rendered by a Windows speaker endpoint (WASAPI loopback).

    The selected microphone is a loopback endpoint returned by
    soundcard.all_microphones(include_loopback=True).
    """

    def __init__(self, device: Optional[str] = None, sample_rate: int = 48000,
                 channels: int = 2, chunk_frames: int = 2048):
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_frames = chunk_frames
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._mic = None
        self._error: Optional[Exception] = None
        self._lock = threading.Lock()
        self._level = 0.0
        self._frames = 0
        self._output_path: Optional[Path] = None

    @staticmethod
    def list_devices() -> list[str]:
        if sc is None:
            raise RuntimeError("Не установлен пакет soundcard. Выполните Install_Dependencies.bat")
        try:
            devices = sc.all_microphones(include_loopback=True)
            return [mic.name for mic in devices if getattr(mic, 'isloopback', True)]
        except Exception as exc:
            raise RuntimeError(f"Не удалось получить WASAPI-устройства: {exc}") from exc

    @staticmethod
    def default_device_name() -> Optional[str]:
        if sc is None:
            return None
        try:
            speaker = sc.default_speaker()
            if speaker is None:
                return None
            # SoundCard names loopback microphones after their speaker endpoint.
            for mic in sc.all_microphones(include_loopback=True):
                if getattr(mic, 'isloopback', False) and mic.name == speaker.name:
                    return mic.name
            return None
        except Exception:
            return None

    @property
    def level(self) -> float:
        with self._lock:
            return self._level

    @property
    def frames_captured(self) -> int:
        with self._lock:
            return self._frames

    @property
    def error(self) -> Optional[Exception]:
        return self._error

    def start(self, output_path: str | Path, on_level: Optional[Callable[[float], None]] = None,
              on_error: Optional[Callable[[Exception], None]] = None):
        if sc is None:
            raise RuntimeError("Не установлен пакет soundcard")
        if self._thread and self._thread.is_alive():
            raise RuntimeError("Захват уже запущен")
        devices = sc.all_microphones(include_loopback=True)
        candidates = [m for m in devices if getattr(m, 'isloopback', True)]
        if self.device:
            matches = [m for m in candidates if m.name == self.device]
            if not matches:
                raise RuntimeError(f"Устройство не найдено: {self.device}. Обновите список устройств.")
            self._mic = matches[0]
        else:
            default_name = self.default_device_name()
            matches = [m for m in candidates if m.name == default_name] if default_name else []
            self._mic = matches[0] if matches else (candidates[0] if candidates else None)
        if self._mic is None:
            raise RuntimeError("Windows не предоставила WASAPI loopback-устройство. Проверьте устройство вывода звука.")

        self._stop.clear()
        self._error = None
        self._output_path = Path(output_path)
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, args=(on_level, on_error), daemon=True)
        self._thread.start()

    def _run(self, on_level, on_error):
        try:
            with wave.open(str(self._output_path), 'wb') as wav:
                wav.setnchannels(self.channels)
                wav.setsampwidth(2)
                wav.setframerate(self.sample_rate)
                with self._mic.recorder(samplerate=self.sample_rate, channels=self.channels) as recorder:
                    while not self._stop.is_set():
                        data = recorder.record(numframes=self.chunk_frames)
                        if data is None or not len(data):
                            continue
                        data = np.asarray(data, dtype=np.float32)
                        if data.ndim == 1:
                            data = data[:, None]
                        if data.shape[1] < self.channels:
                            data = np.repeat(data, self.channels, axis=1)
                        data = data[:, :self.channels]
                        rms = float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0
                        pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype('<i2')
                        wav.writeframesraw(pcm.tobytes())
                        with self._lock:
                            self._level = min(1.0, rms * 3.0)
                            self._frames += len(data)
                        if on_level:
                            on_level(min(1.0, rms * 3.0))
        except Exception as exc:
            self._error = exc
            if on_error:
                on_error(exc)
        finally:
            with self._lock:
                self._level = 0.0

    def stop(self, timeout: float = 5.0):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout)
        self._thread = None
        return self._output_path
