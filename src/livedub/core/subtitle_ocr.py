"""Russian on-screen subtitle OCR and subtitle-only dubbing.

No speech recognition or machine translation is used in this worker. The OCR
reads visible Russian subtitles and sends the same text to the local Piper voice.
"""
from __future__ import annotations

import re
import time
import difflib
import threading
from collections import deque
from queue import Queue, Empty

import numpy as np
from PySide6.QtCore import QThread, Signal


def preprocess_subtitle_image(image):
    """Upscale and improve contrast for outlined subtitles before OCR."""
    import cv2
    frame = np.asarray(image)
    if frame.ndim == 3 and frame.shape[2] >= 3:
        gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.astype(np.uint8)
    # Keep native resolution: upscaling a large screen crop made OCR too slow.
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

def clean_russian_subtitle(text):
    """Remove speaker-name labels and standalone character-name captions."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    # Drop a short speaker label before a colon/dash: "ДЖОН: Иди сюда!"
    cleaned = re.sub(
        r"^\s*[А-ЯЁ][А-ЯЁа-яё-]{1,}(?:\s+[А-ЯЁ][А-ЯЁа-яё-]{1,}){0,2}\s*[:：]\s*",
        "", cleaned, count=1
    )
    cleaned = re.sub(r"^\s*[—–-]\s*", "", cleaned)
    # A short all-caps/name-only caption is a speaker tag, not dialogue.
    words = re.findall(r"[А-Яа-яЁё-]+", cleaned)
    if 1 <= len(words) <= 2 and len(cleaned) <= 24:
        if cleaned.isupper() or (words and words[0][:1].isupper() and not re.search(r"[.!?…]", cleaned)):
            return ""
    return cleaned.strip()


def is_plausible_russian_subtitle(text):
    """Reject OCR noise and non-Russian UI fragments before TTS."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    letters = [ch for ch in cleaned if ch.isalpha()]
    cyr = sum("\u0400" <= ch <= "\u04ff" for ch in letters)
    latin = sum(ch.isascii() and ch.isalpha() for ch in letters)
    if len(letters) < 3 or cyr < 3:
        return False
    if cyr / max(1, len(letters)) < 0.65 or latin > max(2, cyr * 0.25):
        return False
    # A caption made almost entirely of isolated symbols/digits is usually noise.
    words = re.findall(r"[А-Яа-яЁё]{2,}", cleaned)
    return bool(words) and sum(map(len, words)) >= 3


class AudioProsodyProbe:
    """Best-effort loopback prosody sampler; never performs ASR."""
    def __init__(self, device_name=None, sample_rate=16000):
        self.device_name = device_name
        self.sample_rate = sample_rate
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frames = deque(maxlen=12)
        self._thread = None
        self._error = None
        self._paused = threading.Event()

    def start(self):
        self._thread = threading.Thread(target=self._capture, daemon=True)
        self._thread.start()

    def pause(self, value=True):
        if value:
            self._paused.set()
        else:
            self._paused.clear()

    def _capture(self):
        try:
            import soundcard as sc
            devices = sc.all_microphones(include_loopback=True)
            matches = [m for m in devices if getattr(m, "isloopback", True)]
            mic = next((m for m in matches if m.name == self.device_name), None) if self.device_name else None
            if mic is None and matches:
                mic = matches[0]
            if mic is None:
                raise RuntimeError("Не найдено WASAPI loopback-устройство для анализа интонации.")
            with mic.recorder(samplerate=self.sample_rate, channels=1) as recorder:
                while not self._stop.is_set():
                    data = recorder.record(numframes=int(self.sample_rate * 0.20))
                    if data is None or not len(data):
                        continue
                    if self._paused.is_set():
                        continue
                    samples = np.asarray(data, dtype=np.float32).reshape(-1)
                    with self._lock:
                        self._frames.append(samples)
        except Exception as exc:
            self._error = str(exc)

    def snapshot(self):
        with self._lock:
            if not self._frames:
                return {"energy": 0.0, "pitch": 0.0}
            samples = np.concatenate(list(self._frames)).astype(np.float32)
        if samples.size < 1024:
            return {"energy": 0.0, "pitch": 0.0}
        samples = samples[-min(samples.size, 8192):]
        energy = float(np.sqrt(np.mean(samples * samples)))
        # Autocorrelation pitch estimate in a speech range; music/noise can confuse it.
        centered = samples - float(np.mean(samples))
        centered *= np.hanning(len(centered)).astype(np.float32)
        corr = np.correlate(centered, centered, mode="full")[len(centered)-1:]
        min_lag = max(1, int(self.sample_rate / 320))
        max_lag = min(len(corr)-1, int(self.sample_rate / 75))
        pitch = 0.0
        if max_lag > min_lag and corr[0] > 1e-7:
            lag = min_lag + int(np.argmax(corr[min_lag:max_lag]))
            if corr[lag] / corr[0] > 0.18:
                pitch = float(self.sample_rate / lag)
        return {"energy": energy, "pitch": pitch}

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class SubtitleOCRWorker(QThread):
    status = Signal(str)
    subtitle = Signal(str, str)  # original, translated
    speaking = Signal(str)

    def __init__(self, region=None, interval=0.25, min_confidence=0.45,
                 audio_device=None, voice_name="female", speak=True):
        super().__init__()
        self.region = region or {}
        self.interval = max(0.12, float(interval))
        self.min_confidence = float(min_confidence)
        self.audio_device = audio_device
        self.voice_name = voice_name
        self.speak = speak
        self._stop_requested = False
        self._last_original = ""
        self._last_seen = 0.0
        self._pending_candidate = ""
        self._pending_count = 0
        self._last_subtitle_time = 0.0
        self._tts_queue = Queue()  # FIFO без отбрасывания реплик
        self._tts_stop = threading.Event()
        self._tts_thread = None

    def stop(self):
        self._stop_requested = True
        self._tts_stop.set()
        try:
            self._tts_queue.put_nowait(None)
        except Exception:
            pass

    def _tts_loop(self, synthesize_to_wav, play_wav):
        """Synthesize/play in a separate thread so OCR never waits for speech."""
        while not self._tts_stop.is_set():
            try:
                text = self._tts_queue.get(timeout=0.2)
            except Empty:
                continue
            if text is None:
                break
            try:
                self.speaking.emit("Готовлю озвучку…")
                wav_path = synthesize_to_wav(text, self.voice_name, length_scale=0.90)
                if self._tts_stop.is_set():
                    break
                self.speaking.emit("Воспроизвожу реплику…")
                play_wav(wav_path, volume=1.0, device=self.audio_device)
            except Exception as exc:
                self.status.emit(f"Ошибка озвучки: {exc}")
            finally:
                self._tts_queue.task_done()

    def _queue_speech(self, text):
        if not self.speak or not text:
            return
        # Сохраняем каждую новую реплику в FIFO: старые реплики не выбрасываются.
        self._tts_queue.put(text)

    def run(self):
        probe = None
        try:
            import mss
            import easyocr
            from livedub.tts.engine import ensure_voice, synthesize_to_wav, play_wav
            if self.speak:
                ensure_voice(self.voice_name, self.status.emit)
                self._tts_thread = threading.Thread(
                    target=self._tts_loop,
                    args=(synthesize_to_wav, play_wav),
                    daemon=True
                )
                self._tts_thread.start()
            self.status.emit("Загружаю русскую OCR-модель…")
            try:
                ocr = easyocr.Reader(["ru"], gpu=True, verbose=False)
            except Exception:
                self.status.emit("CUDA OCR недоступен — запускаю русскую OCR-модель на CPU…")
                ocr = easyocr.Reader(["ru"], gpu=False, verbose=False)
            self.status.emit("Ищу субтитры в нижней части экрана…")
            frames = 0
            recognized = 0
            with mss.mss() as capture:
                monitor = capture.monitors[1]
                x, y = int(self.region.get("left", 0)), int(self.region.get("top", 0))
                width, height = int(self.region.get("width", 0)), int(self.region.get("height", 0))
                if width <= 0 or height <= 0:
                    # Автоматический режим: нижняя часть экрана, без ручного выделения.
                    left = monitor["left"] + int(monitor["width"] * 0.02)
                    top = monitor["top"] + int(monitor["height"] * 0.62)
                    width = int(monitor["width"] * 0.96)
                    height = int(monitor["height"] * 0.36)
                else:
                    left, top = x, y
                left = max(monitor["left"], min(left, monitor["left"] + monitor["width"] - 1))
                top = max(monitor["top"], min(top, monitor["top"] + monitor["height"] - 1))
                width = max(1, min(width, monitor["left"] + monitor["width"] - left))
                height = max(1, min(height, monitor["top"] + monitor["height"] - top))
                area = {"left": left, "top": top, "width": width, "height": height}
                while not self._stop_requested:
                    shot = np.asarray(capture.grab(area))
                    prepared = preprocess_subtitle_image(shot[:, :, :3])
                    result = ocr.readtext(
                        prepared, detail=1, paragraph=False,
                        decoder="greedy", batch_size=1,
                        canvas_size=1280, mag_ratio=1.0,
                        text_threshold=0.55, low_text=0.30,
                        link_threshold=0.30, min_size=8
                    )
                    parts = []
                    for item in result or []:
                        try:
                            box, text, confidence = item[0], str(item[1]).strip(), float(item[2])
                            # В автоматическом режиме берём только крупные строки
                            # в нижней центральной зоне, отсекая большую часть HUD/меню.
                            if not any((self.region.get(k, 0) or 0) > 0 for k in ("width", "height")):
                                xs = [float(p[0]) for p in box]
                                ys = [float(p[1]) for p in box]
                                cx = (min(xs) + max(xs)) / 2.0
                                cy = (min(ys) + max(ys)) / 2.0
                                box_h = max(ys) - min(ys)
                                img_h, img_w = prepared.shape[:2]
                                if not (0.02 * img_w <= cx <= 0.98 * img_w):
                                    continue
                                if not (0.02 * img_h <= cy <= 0.98 * img_h):
                                    continue
                                if box_h < max(8, img_h * 0.010):
                                    continue
                        except Exception:
                            continue
                        if text and confidence >= max(0.30, self.min_confidence):
                            parts.append(text)
                    candidate = re.sub(r"\s+", " ", " ".join(parts)).strip()
                    frames += 1
                    if is_plausible_russian_subtitle(candidate):
                        # Do not speak OCR's transient partial readings. A caption must
                        # survive two consecutive OCR passes before entering the TTS queue.
                        if self._pending_candidate:
                            pending_similarity = difflib.SequenceMatcher(
                                None, candidate.lower(), self._pending_candidate.lower()
                            ).ratio()
                        else:
                            pending_similarity = 0.0
                        if pending_similarity >= 0.88:
                            self._pending_count += 1
                            # Keep the fuller version when OCR adds words on the next frame.
                            if len(candidate) >= len(self._pending_candidate):
                                self._pending_candidate = candidate
                        else:
                            self._pending_candidate = candidate
                            self._pending_count = 1

                        if self._pending_count >= 2:
                            stable = self._pending_candidate
                            now = time.monotonic()
                            similarity = difflib.SequenceMatcher(
                                None, stable.lower(), self._last_original.lower()
                            ).ratio() if self._last_original else 0.0
                            is_extension = bool(self._last_original) and (
                                stable.lower() in self._last_original.lower()
                                or self._last_original.lower() in stable.lower()
                            )
                            if (similarity < 0.90 and not is_extension) or now - self._last_seen > 12:
                                self._last_original, self._last_seen = stable, now
                                recognized += 1
                                self.subtitle.emit(stable, stable)
                                if self.speak:
                                    self._queue_speech(stable)
                                self.status.emit("Субтитр подтверждён. Озвучиваю и продолжаю поиск…")
                            self._pending_count = 0
                            self._pending_candidate = ""
                    else:
                        self._pending_count = 0
                        self._pending_candidate = ""
                    if frames and frames % 40 == 0:
                        self.status.emit(
                            f"Поиск субтитров работает. Проверено кадров: {frames}; распознано новых реплик: {recognized}"
                        )
                    time.sleep(self.interval)
        except Exception as exc:
            self.status.emit(f"Ошибка режима субтитров: {exc}")
        finally:
            self._tts_stop.set()
            try:
                self._tts_queue.put_nowait(None)
            except Exception:
                pass
            if self._tts_thread and self._tts_thread.is_alive():
                self._tts_thread.join(timeout=1.0)
            if probe:
                probe.stop()
