# Contributing to LiveDub RU

Thank you for your interest in improving LiveDub RU. The project is an early-stage prototype, so focused, reproducible contributions are especially useful.

## Before you start

- Check existing issues and pull requests to avoid duplicate work.
- For a significant change, open an issue first to discuss the approach.
- Do not commit downloaded models, recordings, API keys, personal data, or other large/generated files.
- Respect the licenses and terms of all third-party libraries, models, and voice assets.

## Bug reports

Include:

- Windows version and Python version.
- CPU/GPU model and whether CUDA is enabled.
- The selected LiveDub RU mode and audio device.
- Exact steps to reproduce the issue.
- Relevant application log output (remove personal information first).
- Expected and actual behavior.

## Pull requests

- Keep changes focused and explain the problem they solve.
- Update documentation when behavior or setup steps change.
- Add or update tests where practical.
- Run `py -3.12 -m pytest -q` before submitting.
- Do not claim a feature is supported unless it has been implemented and tested.

## Development environment

The current supported development target is Windows 10/11 x64 with Python 3.12. Install dependencies with `Install_Dependencies.bat`.
