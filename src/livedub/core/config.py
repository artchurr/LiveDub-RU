from dataclasses import dataclass
from pathlib import Path

@dataclass
class AppConfig:
    source_language: str = "auto"
    target_language: str = "ru"
    original_volume: float = 0.35
    dub_volume: float = 1.0
    speech_threshold: float = 0.55
    max_segment_seconds: float = 8.0
    source_mode: str = "pc"  # pc | remote_play | capture_card
    remote_client: str = "PS Remote Play"
    capture_device_name: str = ""
    output_device_name: str = "По умолчанию"
    root: Path = Path(__file__).resolve().parents[3]
