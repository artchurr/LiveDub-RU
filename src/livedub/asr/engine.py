class FasterWhisperEngine:
    """Local ASR adapter; model is downloaded separately into models/."""
    def __init__(self, model_path, device="cuda", compute_type="float16"):
        self.model_path, self.device, self.compute_type = model_path, device, compute_type
        self._model = None

    def load(self):
        from faster_whisper import WhisperModel
        self._model = WhisperModel(str(self.model_path), device=self.device, compute_type=self.compute_type)

    def transcribe(self, audio, sample_rate):
        if self._model is None:
            self.load()
        segments, _ = self._model.transcribe(audio, vad_filter=True, beam_size=1)
        return " ".join(s.text.strip() for s in segments).strip()
