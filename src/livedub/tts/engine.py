"""Local Russian speech synthesis using Piper TTS."""
from pathlib import Path
from urllib.request import urlretrieve
import wave
import re
import tempfile
import os

_VOICE_CACHE = {}
_SILERO_CACHE = {}
SILERO_SPEAKERS = {"female": "xenia", "male": "aidar"}

VOICE_FILES = {
    "female": {"stem": "ru_RU-irina-medium", "folder": "irina"},
    "male": {"stem": "ru_RU-dmitri-medium", "folder": "dmitri"},
}
BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/{folder}/medium/{filename}"


def _load_silero(progress=None):
    """Load/cache the local Russian Silero v4 TTS model (download on first use)."""
    cache_key = "silero-ru-v4"
    if cache_key in _SILERO_CACHE:
        cached = _SILERO_CACHE[cache_key]
        if isinstance(cached, Exception):
            raise cached
        return cached
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "Silero не установлен. Запустите Install_Silero_GPU.bat (для RTX 4060) "
            "или установите PyTorch вручную."
        ) from exc
    if progress:
        progress("Загружаю локальную русскую модель Silero TTS (первый запуск может занять несколько минут)…")
    try:
        model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language="ru",
            speaker="v4_ru",
            trust_repo=True,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        _SILERO_CACHE[cache_key] = (model, torch, device)
        return _SILERO_CACHE[cache_key]
    except Exception as exc:
        error = RuntimeError(f"Не удалось загрузить Silero TTS: {exc}")
        _SILERO_CACHE[cache_key] = error
        raise error from exc


def voice_paths(voice_name: str, models_dir: Path | None = None):
    models_dir = models_dir or Path(__file__).resolve().parents[3] / "models" / "voices"
    stem = VOICE_FILES[voice_name]["stem"]
    return models_dir / f"{stem}.onnx", models_dir / f"{stem}.onnx.json"

def ensure_voice(voice_name: str, progress=None):
    if voice_name not in VOICE_FILES:
        raise RuntimeError("Неизвестный голос.")
    try:
        _load_silero(progress)
        return Path("Silero RU v4 (локальная модель)")
    except Exception as silero_error:
        if progress:
            progress(f"Silero недоступен, использую резервный Piper: {silero_error}")
    model, config = voice_paths(voice_name)
    model.parent.mkdir(parents=True, exist_ok=True)
    for path in (model, config):
        if not path.exists() or path.stat().st_size < 100:
            if progress: progress(f"Загрузка файла {path.name}…")
            url = BASE_URL.format(folder=VOICE_FILES[voice_name]["folder"], filename=path.name)
            tmp = path.with_suffix(path.suffix + ".part")
            try:
                urlretrieve(url, tmp)
                if tmp.stat().st_size < 100:
                    raise RuntimeError("Скачанный файл слишком мал.")
                tmp.replace(path)
            finally:
                if tmp.exists(): tmp.unlink()
    return model

def normalize_russian_text(text: str) -> str:
    """Lightweight normalization for OCR captions before Russian speech synthesis."""
    value = str(text or "").replace("ё", "ё").replace("Ё", "Ё")
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"\s+([,.;:!?…])", r"\1", value)
    value = re.sub(r"([,;:])(?=\S)", r"\1 ", value)
    value = re.sub(r"\.{4,}", "…", value)
    # Common interface/game abbreviations that are frequently read letter-by-letter.
    replacements = {
        r"(?<![А-Яа-яЁё])т\.\s*д\.(?=\s|$|[,!?])": "и так далее",
        r"(?<![А-Яа-яЁё])т\.\s*п\.(?=\s|$|[,!?])": "и тому подобное",
        r"(?<![А-Яа-яЁё])т\.\s*е\.(?=\s|$|[,!?])": "то есть",
        r"(?<![А-Яа-яЁё])т\.\s*к\.(?=\s|$|[,!?])": "так как",
        r"(?<![А-Яа-яЁё])г\.(?=\s|$|[,!?])": "город",
        r"(?<![А-Яа-яЁё])ул\.(?=\s|$|[,!?])": "улица",
    }
    for pattern, replacement in replacements.items():
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
    return value


def synthesize_to_wav(text: str, voice_name="female", output_path=None, length_scale=1.0):
    text = normalize_russian_text(text)
    if not text:
        raise RuntimeError("Нет русского текста для озвучивания.")
    try:
        silero_model, torch, device = _load_silero()
        speaker = SILERO_SPEAKERS.get(voice_name, "xenia")
        # Short clauses retain pauses and sound more natural than one flattened run-on sentence.
        with torch.inference_mode():
            audio = silero_model.apply_tts(
                text=text,
                speaker=speaker,
                sample_rate=48000,
            )
        import soundfile as sf
        if output_path is None:
            recordings = Path(__file__).resolve().parents[3] / "recordings"
            recordings.mkdir(parents=True, exist_ok=True)
            fd, unique_path = tempfile.mkstemp(prefix="subtitle_", suffix=".wav", dir=recordings)
            os.close(fd)
            output_path = Path(unique_path)
        else:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), audio.detach().cpu().numpy(), 48000)
        return output_path
    except Exception:
        # Keep existing installations usable if Silero is not installed or unavailable.
        pass

    from piper import PiperVoice
    from piper.config import SynthesisConfig
    model_path, _ = voice_paths(voice_name)
    if not model_path.exists():
        raise RuntimeError("Голос Piper не установлен. Сначала нажмите «Установить голоса Piper». ")
    cache_key = str(model_path.resolve())
    voice = _VOICE_CACHE.get(cache_key)
    if voice is None:
        voice = PiperVoice.load(str(model_path))
        _VOICE_CACHE[cache_key] = voice
    if output_path is None:
        recordings = Path(__file__).resolve().parents[3] / "recordings"
        recordings.mkdir(parents=True, exist_ok=True)
        fd, unique_path = tempfile.mkstemp(prefix="subtitle_", suffix=".wav", dir=recordings)
        os.close(fd)
        output_path = Path(unique_path)
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    syn_config = SynthesisConfig(length_scale=max(0.7, min(1.5, float(length_scale))))
    with wave.open(str(output_path), "wb") as wav_file:
        voice.synthesize_wav(text.strip(), wav_file, syn_config=syn_config)
    return output_path

def _resolve_output_device(sd, requested_name=None):
    """Resolve a Windows output endpoint from the selected WASAPI loopback name."""
    if not requested_name:
        return None
    wanted = str(requested_name).lower()
    wanted = re.sub(r"\s*\(.*?loopback.*?\)", "", wanted)
    try:
        devices = sd.query_devices()
        candidates = []
        for index, device in enumerate(devices):
            if int(device.get("max_output_channels", 0)) < 1:
                continue
            name = str(device.get("name", "")).lower()
            score = 0
            if wanted and wanted in name:
                score = 3
            elif name and (name in wanted or wanted in name):
                score = 2
            else:
                left = set(re.findall(r"[a-zа-яё0-9]+", wanted))
                right = set(re.findall(r"[a-zа-яё0-9]+", name))
                overlap = len(left & right)
                if overlap >= 2:
                    score = 1
            if score:
                candidates.append((score, index))
        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1]
    except Exception:
        pass
    return None


def play_wav(path, volume=1.0, device=None):
    import sounddevice as sd
    import soundfile as sf
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    audio = audio * max(0.0, min(1.0, float(volume)))
    output_device = _resolve_output_device(sd, device)
    sd.play(audio, sample_rate, device=output_device)
    sd.wait()
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:
        pass
