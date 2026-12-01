from livedub.core.config import AppConfig


def test_default_target_is_russian():
    assert AppConfig().target_language == "ru"


def test_default_source_is_pc():
    assert AppConfig().source_mode == "pc"


def test_supported_source_modes_are_documented():
    text = (AppConfig().root / "README.md").read_text(encoding="utf-8")
    for mode in ("PC Mode", "Remote Play Mode", "Capture Card Mode"):
        assert mode in text
