from dataclasses import dataclass
from time import perf_counter

@dataclass
class SpeechJob:
    audio: object
    sample_rate: int
    started_at: float

@dataclass
class SpeechResult:
    original_text: str
    translated_text: str
    audio_path: str | None = None
    elapsed_ms: float = 0.0

class OfflinePipeline:
    """Orchestrator placeholder; engines are plugged in independently."""
    def __init__(self, asr=None, translator=None, tts=None):
        self.asr, self.translator, self.tts = asr, translator, tts

    def process(self, job: SpeechJob) -> SpeechResult:
        start = perf_counter()
        if not all((self.asr, self.translator, self.tts)):
            raise RuntimeError("Локальные модели ещё не подключены. Это стартовый каркас проекта.")
        text = self.asr.transcribe(job.audio, job.sample_rate)
        translated = self.translator.translate(text)
        audio_path = self.tts.synthesize(translated)
        return SpeechResult(text, translated, str(audio_path), (perf_counter()-start)*1000)
