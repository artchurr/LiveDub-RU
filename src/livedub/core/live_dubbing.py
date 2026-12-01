"""Near-real-time English-to-Russian dubbing with silence-aware segmentation."""
from __future__ import annotations

import difflib
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal


class SessionDucker:
    """Best-effort Windows per-session ducking through pycaw; restores exact levels."""
    def __init__(self, target_level: float = 0.22):
        self.target_level = max(0.05, min(1.0, float(target_level)))
        self._saved = []

    def duck(self):
        if self._saved:
            return
        try:
            from pycaw.pycaw import AudioUtilities
            import os
            for session in AudioUtilities.GetAllSessions():
                try:
                    process = session.Process
                    if process is None or process.pid == os.getpid():
                        continue
                    volume = session.SimpleAudioVolume
                    old = float(volume.GetMasterVolume())
                    if old <= 0.001:
                        continue
                    self._saved.append((volume, old))
                    volume.SetMasterVolume(min(old, self.target_level), None)
                except Exception:
                    continue
        except Exception:
            # Unsupported systems continue without ducking; UI/log reports this.
            return

    def restore(self):
        saved, self._saved = self._saved, []
        for volume, old in saved:
            try:
                volume.SetMasterVolume(old, None)
            except Exception:
                pass


class LiveDubbingWorker(QThread):
    status = Signal(str)
    transcript = Signal(str)
    translated = Signal(str)
    failed = Signal(str)

    def __init__(self, device_name: str, voice_name: str = "female",
                 language: str | None = None, chunk_seconds: float = 2.8,
                 silence_seconds: float = 0.32, duck_original: bool = True,
                 duck_level: float = 0.22, prefer_cuda: bool = True):
        super().__init__()
        self.device_name = device_name
        self.voice_name = voice_name
        self.language = language
        self.max_utterance_seconds = max(2.0, float(chunk_seconds))
        self.silence_seconds = max(0.20, float(silence_seconds))
        self.duck_original = bool(duck_original)
        self.prefer_cuda = bool(prefer_cuda)
        self.ducker = SessionDucker(duck_level)
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def run(self):
        try:
            self._run_pipeline()
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.ducker.restore()

    def _run_pipeline(self):
        try:
            import soundcard as sc
        except Exception as exc:
            raise RuntimeError("Не установлен soundcard. Запустите Install_Dependencies.bat.") from exc

        from faster_whisper import WhisperModel
        from livedub.translation.engine import is_language_package_installed, translate_text
        from livedub.tts.engine import voice_paths
        from piper import PiperVoice
        from piper.config import SynthesisConfig
        import sounddevice as sd

        if not is_language_package_installed("en", "ru"):
            raise RuntimeError("Не установлена модель Argos EN → RU. Установите её на вкладке «Распознавание и перевод».")
        model_path, _ = voice_paths(self.voice_name)
        if not model_path.exists():
            raise RuntimeError("Голос Piper не установлен. Установите его на вкладке «Нейроголоса».")
        mics = sc.all_microphones(include_loopback=True)
        matches = [m for m in mics if m.name == self.device_name and getattr(m, "isloopback", True)]
        if not matches:
            raise RuntimeError(f"Не найдено WASAPI loopback-устройство: {self.device_name}. Обновите список устройств.")

        self.status.emit("Загружаю быструю модель распознавания…")
        # RTX path is attempted first; if CUDA/cuDNN is not configured, fall
        # back automatically to the lightweight CPU model.
        asr = None
        if self.prefer_cuda:
            try:
                asr = WhisperModel("small", device="cuda", compute_type="float16")
                self.status.emit("Whisper small работает на NVIDIA GPU.")
            except Exception:
                asr = None
        if asr is None:
            asr = WhisperModel("tiny", device="cpu", compute_type="int8")
            self.status.emit("Whisper tiny работает на CPU (режим низкой задержки).")
        voice = PiperVoice.load(str(model_path))
        syn_config = SynthesisConfig(length_scale=0.94)

        recordings = Path(__file__).resolve().parents[3] / "recordings" / "live_dubbing"
        recordings.mkdir(parents=True, exist_ok=True)
        rate = 16000
        frame_seconds = 0.12
        frames = int(rate * frame_seconds)
        max_frames = int(rate * self.max_utterance_seconds)
        silence_frames = max(1, int(self.silence_seconds / frame_seconds))
        speech_frames = []
        speech_sample_count = 0
        silence_count = 0
        in_speech = False
        last_text = ""
        chunk_index = 0
        self.status.emit("Слушаю игру. Реплика обрабатывается после короткой паузы…")

        with matches[0].recorder(samplerate=rate, channels=1) as recorder:
            while not self._stop_requested:
                data = recorder.record(numframes=frames)
                if data is None or len(data) == 0:
                    continue
                frame = np.asarray(data, dtype=np.float32).reshape(-1)
                rms = float(np.sqrt(np.mean(np.square(frame)))) if frame.size else 0.0
                threshold = 0.006
                if rms >= threshold:
                    speech_frames.append(frame.copy())
                    speech_sample_count += len(frame)
                    in_speech = True
                    silence_count = 0
                elif in_speech:
                    speech_frames.append(frame.copy())
                    speech_sample_count += len(frame)
                    silence_count += 1

                duration = speech_sample_count / rate
                should_process = in_speech and (
                    silence_count >= silence_frames or duration >= self.max_utterance_seconds
                )
                if not should_process:
                    continue

                audio = np.concatenate(speech_frames) if speech_frames else np.empty(0, dtype=np.float32)
                speech_frames.clear()
                speech_sample_count = 0
                in_speech = False
                silence_count = 0
                if len(audio) < int(rate * 0.38):
                    continue

                pipeline_started = time.perf_counter()
                self.status.emit("Распознаю реплику…")
                # In this MVP the translation pair is EN→RU. Pinning English
                # when the UI is on Auto avoids an unnecessary language-detection pass.
                asr_language = self.language or "en"
                asr_started = time.perf_counter()
                segments, info = asr.transcribe(
                    audio, language=asr_language, vad_filter=False,
                    beam_size=1, best_of=1, condition_on_previous_text=False,
                )
                utterance = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
                if not utterance:
                    continue
                normalized = " ".join(utterance.lower().split())
                similarity = difflib.SequenceMatcher(None, normalized, last_text).ratio() if last_text else 0.0
                if normalized == last_text or (len(normalized) > 18 and similarity > 0.92):
                    continue
                last_text = normalized
                detected_language = getattr(info, "language", None)
                asr_seconds = time.perf_counter() - asr_started
                self.transcript.emit(f"[{detected_language or 'неизвестно'}] {utterance}")

                if detected_language and detected_language != "en":
                    self.status.emit(f"Обнаружен язык {detected_language}; в этой версии перевод настроен на английский → русский.")
                    continue

                self.status.emit("Перевожу реплику…")
                translation_started = time.perf_counter()
                russian = translate_text(utterance, "en", "ru").strip()
                translation_seconds = time.perf_counter() - translation_started
                if not russian:
                    continue
                self.translated.emit(russian)

                chunk_index += 1
                wav_path = recordings / f"live_{datetime.now():%Y%m%d_%H%M%S}_{chunk_index:04d}.wav"
                tts_started = time.perf_counter()
                with wave.open(str(wav_path), "wb") as wav_file:
                    voice.synthesize_wav(russian, wav_file, syn_config=syn_config)
                output, output_rate = _read_wav_float32(wav_path)
                tts_seconds = time.perf_counter() - tts_started
                processing_seconds = time.perf_counter() - pipeline_started

                # Flush buffered loopback audio before speaking so our own TTS is
                # less likely to be captured as source speech.
                self.status.emit(
                    f"Озвучиваю… распознавание {asr_seconds:.1f}с · "
                    f"перевод {translation_seconds:.1f}с · синтез {tts_seconds:.1f}с"
                )
                if self.duck_original:
                    self.ducker.duck()
                try:
                    sd.play(output, output_rate)
                    sd.wait()
                finally:
                    if self.duck_original:
                        self.ducker.restore()
                # Clear the capture queue after playback to avoid translating TTS.
                # Drop a short stale tail, not several seconds of buffered game audio.
                if not self._stop_requested:
                    recorder.record(numframes=int(rate * 0.06))
                self.status.emit(
                    f"Готово за {processing_seconds:.1f}с обработки "
                    f"(ASR {asr_seconds:.1f}с / перевод {translation_seconds:.1f}с / TTS {tts_seconds:.1f}с). Слушаю дальше…"
                )

        self.status.emit("Автоматическая озвучка остановлена.")


def _read_wav_float32(path: Path):
    with wave.open(str(path), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise RuntimeError("Piper создал WAV в неподдерживаемом формате.")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio, rate
