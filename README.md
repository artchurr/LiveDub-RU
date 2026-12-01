# LiveDub RU

**A Windows desktop prototype for near-real-time English-to-Russian game dubbing and Russian on-screen subtitle reading.**

LiveDub RU explores two separate workflows: translating spoken English from system audio into Russian speech, and reading already-Russian on-screen subtitles with OCR and speaking them aloud. It is an experimental project; it does not provide exact actor-voice cloning, speaker separation, or lip synchronization.

[Русская версия](README_RU.md)

## Current capabilities

- Windows desktop interface built with PySide6.
- Capture of Windows playback audio through WASAPI loopback.
- Near-real-time English speech recognition with faster-whisper. The live dubbing pipeline currently translates **English to Russian** using an installed Argos Translate language package.
- Russian speech synthesis using Silero TTS v4 when available, with Piper as a fallback.
- OCR-based reading of Russian subtitles from a user-selected screen region using EasyOCR. This subtitle-only workflow sends recognized Russian text directly to TTS; it does not run Whisper or machine translation.
- Separate workers/queues for subtitle recognition and speech synthesis, plus basic duplicate filtering and text cleanup.
- Optional original-audio ducking during dubbed playback.

## Connection modes shown in the interface

- **PC Mode** — captures the selected Windows playback device for PC game audio.
- **Remote Play Mode** — intended for audio from a streaming client running on the PC; the client audio must be routed through a Windows playback device available to loopback capture.
- **Capture Card Mode** — the interface includes this selection, but direct capture-card audio input is not implemented in this version.

## Project status and limitations

This is an early-stage, independently developed prototype. Features and performance may change.

- Live speech translation is currently configured for English → Russian. Other source-language pairs are not implemented in this version.
- Subtitle OCR reads visible Russian text; accuracy depends on font, contrast, animation, and screen layout. The default capture region is on the primary display.
- Subtitle-only mode does not translate dialogue from another language; it reads Russian subtitles already displayed by the game.
- Speech is processed in short chunks after pauses. This is near-real-time, not word-level simultaneous interpretation, and latency depends on hardware and model settings.
- Silero/Piper output is synthetic speech, not a recreation of the original actor's voice or emotion.
- Prosody estimation is approximate and can be affected by music, sound effects, and other audio.
- Capture-card audio input is not implemented yet. For console streaming, route the streaming client's audio through a Windows playback device that supports loopback capture.
- Exclusive-fullscreen games may cover the overlay; borderless or windowed mode may work better.
- Model files are not included in this repository. Some models are downloaded on first use and cached locally.

## Requirements

- Windows 10 or Windows 11, 64-bit.
- Python 3.12 (64-bit).
- Internet access for installing Python packages and downloading required models on first use. After models are downloaded, core inference can run locally; exact offline behavior depends on which models have been installed.
- A Windows playback device available through WASAPI loopback.
- NVIDIA GPU is optional. The live pipeline attempts CUDA when available and falls back to a small CPU Whisper model if GPU initialization fails.

## Installation

1. Download and extract this repository.
2. Install Python 3.12 x64 and ensure the Python Launcher (`py.exe`) is available.
3. Run `Install_Dependencies.bat`.
4. Run `START.bat`.
5. Open the relevant tab in the application and install/download the required language or voice models when prompted.

### Optional NVIDIA setup for Silero

For a compatible NVIDIA driver and CUDA setup, run `Install_Silero_GPU.bat`. This installs a CUDA-enabled PyTorch build. GPU support is optional; the application can use CPU inference where supported.

## Usage

### Live English → Russian dubbing

1. Start the application.
2. Select the Windows playback/loopback device that carries the game audio.
3. Install the Argos English → Russian language package and a Russian voice/model if they are not already installed.
4. Start live dubbing.
5. The app captures short speech segments, recognizes English, translates them to Russian, synthesizes Russian speech, and plays it back.

### Read and speak Russian on-screen subtitles

1. Open **Перевод субтитров**.
2. Select the subtitle region on screen (or adjust its coordinates).
3. Choose the output device and voice settings.
4. Start subtitle recognition and dubbing.

This mode recognizes Russian text already visible on screen and speaks it; it does not translate the original game audio.

## Repository layout

```text
.
├── src/livedub/
│   ├── asr/          # speech recognition adapter
│   ├── audio/        # Windows loopback capture
│   ├── core/         # configuration, live dubbing, OCR workers
│   ├── translation/  # Argos Translate integration
│   ├── tts/          # Silero/Piper speech synthesis
│   └── ui/           # PySide6 desktop interface
├── tests/            # automated tests
├── requirements.txt
├── pyproject.toml
├── run.py
├── START.bat
└── Install_Dependencies.bat
```

## Development and tests

Install the dependencies, then run:

```powershell
py -3.12 -m pytest -q
```

The current automated test suite covers basic configuration defaults and documentation of source modes. It does not yet provide end-to-end tests for audio capture, OCR, translation, or TTS.

## Contributing

Bug reports, reproducible performance measurements, documentation improvements, and focused pull requests are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

A project license has not yet been selected. Until a license is added, do not assume that the source code may be redistributed, modified, or used commercially. Third-party packages and voice/model files remain subject to their own licenses and terms.
