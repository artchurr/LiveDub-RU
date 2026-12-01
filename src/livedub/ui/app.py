import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt, QTimer, QThread, Signal, QPoint, QRect
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QLabel, QPushButton, QComboBox, QSlider, QGroupBox, QTextEdit,
    QStatusBar, QFormLayout, QProgressBar, QScrollArea, QSizePolicy, QTabWidget, QCheckBox, QSpinBox, QRubberBand)

from livedub.audio.capture import WasapiLoopbackCapture
from livedub.core.live_dubbing import LiveDubbingWorker
from livedub.core.subtitle_ocr import SubtitleOCRWorker

class TranscriptionWorker(QThread):
    finished_text = Signal(str)
    failed = Signal(str)

    def __init__(self, audio_path, language=None):
        super().__init__()
        self.audio_path = str(audio_path)
        self.language = language

    def run(self):
        try:
            from faster_whisper import WhisperModel
            # CPU int8 is the most compatible default; CUDA can be enabled later
            # after installing the matching CUDA/cuDNN runtime.
            model = WhisperModel("small", device="cpu", compute_type="int8")
            # Decode PCM WAV ourselves and pass float32 samples to faster-whisper.
            # This avoids PyAV's av.open(metadata_errors=...) compatibility issue.
            with wave.open(self.audio_path, "rb") as wav:
                channels = wav.getnchannels()
                sample_width = wav.getsampwidth()
                sample_rate = wav.getframerate()
                frames = wav.readframes(wav.getnframes())
            if sample_width != 2:
                raise RuntimeError(f"Неподдерживаемый WAV: {sample_width * 8} бит. Нужен PCM 16-bit.")
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            if channels > 1:
                audio = audio.reshape(-1, channels).mean(axis=1)
            if sample_rate != 16000 and audio.size:
                old_positions = np.arange(audio.size, dtype=np.float64) / sample_rate
                new_size = max(1, int(round(audio.size * 16000 / sample_rate)))
                new_positions = np.arange(new_size, dtype=np.float64) / 16000
                audio = np.interp(new_positions, old_positions, audio).astype(np.float32)
            if audio.size == 0:
                raise RuntimeError("WAV-файл пустой. Запишите звук игры ещё раз.")
            segments, info = model.transcribe(
                audio,
                language=self.language,
                vad_filter=True,
                beam_size=1,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            if not text:
                text = "Речь не обнаружена. Попробуйте записать более длинный фрагмент с чёткой речью."
            self.finished_text.emit(f"Язык: {info.language} | Распознанный текст:\n{text}")
        except Exception as exc:
            self.failed.emit(str(exc))


STYLE = """
QMainWindow, QWidget { background: #11151d; color: #e8edf5; font-family: 'Segoe UI'; font-size: 10pt; }
QGroupBox { border: 1px solid #303b4b; border-radius: 10px; margin-top: 12px; padding: 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #8eb8ff; }
QPushButton { background: #2864c5; border: 0; border-radius: 8px; padding: 10px 18px; color: white; font-weight: 600; }
QPushButton:disabled { background: #394454; color: #9ba7b7; }
QComboBox, QTextEdit { background: #1a2230; border: 1px solid #354255; border-radius: 7px; padding: 7px; }
QComboBox { min-height: 20px; }
QPushButton { min-height: 20px; }
QGroupBox { margin-top: 16px; padding: 14px; }
QLabel { padding: 1px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #151c27; width: 12px; margin: 2px; }
QScrollBar::handle:vertical { background: #40516a; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QSlider::groove:horizontal { height: 6px; background: #354255; border-radius: 3px; }
QSlider::handle:horizontal { background: #75a9ff; width: 14px; margin: -5px 0; border-radius: 7px; }
QProgressBar { background:#1a2230; border:1px solid #354255; border-radius:5px; height:14px; text-align:center; }
QProgressBar::chunk { background:#35b779; border-radius:4px; }
"""


class TranslationWorker(QThread):
    status = Signal(str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, text=None, install_only=False):
        super().__init__()
        self.text = text
        self.install_only = install_only

    def run(self):
        try:
            from livedub.translation.engine import ensure_language_package, translate_text
            if self.install_only:
                ensure_language_package("en", "ru", self.status.emit)
                self.done.emit("Модель перевода EN → RU установлена. Теперь можно переводить распознанные реплики без интернета.")
            else:
                self.status.emit("Перевод текста…")
                result = translate_text(self.text or "", "en", "ru")
                self.done.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class TTSWorker(QThread):
    status = Signal(str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, action, voice="female", text="", volume=1.0):
        super().__init__()
        self.action, self.voice, self.text, self.volume = action, voice, text, volume

    def run(self):
        try:
            from livedub.tts.engine import ensure_voice, synthesize_to_wav, play_wav
            if self.action == "install":
                path = ensure_voice(self.voice, self.status.emit)
                self.done.emit(f"Голос установлен: {path.name}")
            else:
                self.status.emit("Синтез русской речи Silero / Piper…")
                path = synthesize_to_wav(self.text, self.voice)
                self.status.emit("Воспроизведение русской озвучки…")
                play_wav(path, self.volume)
                self.done.emit(f"Озвучка завершена. WAV сохранён: {path}")
        except Exception as exc:
            self.failed.emit(str(exc))


class ScreenRegionSelector(QWidget):
    """Full-screen drag selector. Emits coordinates relative to primary screen."""
    selected = Signal(int, int, int, int)
    cancelled = Signal()

    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.origin = QPoint()
        self.rubber = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self.setStyleSheet("background: rgba(0,0,0,65);")
        screen = QApplication.primaryScreen()
        self.screen_geometry = screen.geometry()
        self.setGeometry(self.screen_geometry)

    def paintEvent(self, event):
        from PySide6.QtGui import QPainter, QColor, QFont
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 65))
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        painter.drawText(30, 48, "Выделите мышью область субтитров")
        painter.setFont(QFont("Segoe UI", 11))
        painter.drawText(30, 78, "Зажмите левую кнопку и обведите субтитры. Esc — отмена.")
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.origin = event.position().toPoint()
            self.rubber.setGeometry(QRect(self.origin, self.origin))
            self.rubber.show()

    def mouseMoveEvent(self, event):
        if self.rubber.isVisible():
            self.rubber.setGeometry(QRect(self.origin, event.position().toPoint()).normalized())

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or not self.rubber.isVisible():
            return
        rect = self.rubber.geometry().normalized()
        self.rubber.hide()
        if rect.width() < 40 or rect.height() < 20:
            self.cancelled.emit()
            self.close()
            return
        self.selected.emit(rect.x(), rect.y(), rect.width(), rect.height())
        self.close()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            self.close()
        else:
            super().keyPressEvent(event)


class SubtitleOverlay(QWidget):
    """Always-on-top, click-through translated subtitle bar."""
    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.WindowTransparentForInput |
                         Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.label = QLabel("")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setWordWrap(True)
        self.label.setStyleSheet(
            "QLabel { color: white; background: rgba(0,0,0,205); "
            "border: 1px solid rgba(255,255,255,70); border-radius: 10px; "
            "padding: 12px 22px; font: 600 21pt 'Segoe UI'; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        self.resize(1100, 100)
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen.left() + (screen.width()-1100)//2,
                         screen.top() + int(screen.height()*0.78), 1100, 100)

    def set_text(self, text):
        self.label.setText(text)
        self.adjustSize()
        screen = QApplication.primaryScreen().geometry()
        width = min(1400, screen.width()-40)
        self.resize(width, max(90, self.sizeHint().height()))
        self.move(screen.left()+(screen.width()-self.width())//2,
                  screen.top()+int(screen.height()*0.78))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LiveDub RU 0.10.9 — автоматическая игровая озвучка")
        self.resize(1180, 820)
        self.setMinimumSize(980, 680)
        self.capture = None
        self.last_recording = None
        self.asr_worker = None
        self.translation_worker = None
        self.tts_worker = None
        self.live_worker = None
        self.subtitle_worker = None
        self.region_selector = None
        self.subtitle_overlay = SubtitleOverlay()
        self.last_translated = ""
        self.last_transcript = ""
        self.last_level = 0.0
        self._build_ui()
        self.refresh_devices()
        self.meter_timer = QTimer(self)
        self.meter_timer.timeout.connect(self.update_meter)
        self.meter_timer.start(100)

    def _build_ui(self):
        # Responsive page: use the full available window width.
        # A fixed maximum width here caused clipping in the previous build.
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(22, 18, 22, 22)
        layout.setSpacing(10)
        head = QHBoxLayout()
        title = QLabel("LiveDub RU"); title.setStyleSheet("font-size: 25pt; font-weight: 700; color: #8eb8ff;")
        head.addWidget(title); head.addStretch(); head.addWidget(QLabel("LOCAL AI · OFFLINE PROCESSING"))
        layout.addLayout(head)
        subtitle = QLabel("Перевод и нейроозвучка игр на ПК и консолях")
        subtitle.setStyleSheet("color: #9eabbc; font-size: 11pt;"); layout.addWidget(subtitle)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        layout.addWidget(self.tabs, 1)
        source_page = QWidget(); source_layout = QVBoxLayout(source_page)
        translate_page = QWidget(); translate_layout_page = QVBoxLayout(translate_page)
        voice_page = QWidget(); voice_layout = QVBoxLayout(voice_page)
        log_page = QWidget(); log_layout_page = QVBoxLayout(log_page)
        subtitle_page = QWidget(); subtitle_layout = QVBoxLayout(subtitle_page)
        self.tabs.addTab(source_page, "Главная и аудио")
        self.tabs.addTab(translate_page, "Распознавание и перевод")
        self.tabs.addTab(voice_page, "Нейроголоса")
        self.tabs.addTab(subtitle_page, "Перевод субтитров")
        self.tabs.addTab(log_page, "Журнал")

        source_box = QGroupBox("Источник игрового звука")
        form = QFormLayout(source_box)
        self.mode = QComboBox()
        self.mode.addItem("ПК — системный звук любой игры", "pc")
        self.mode.addItem("Remote Play — звук приложения на ПК", "remote_play")
        self.mode.addItem("Карта захвата — HDMI-аудио консоли", "capture_card")
        self.mode.currentIndexChanged.connect(self.update_source_ui)
        form.addRow("Режим подключения", self.mode)
        self.client = QComboBox(); self.client.addItems(["PS Remote Play", "Xbox Remote Play / Xbox app", "Chiaki / Chiaki-ng", "Steam Link", "Moonlight", "Другое приложение"])
        form.addRow("Remote Play / стриминг-клиент", self.client)
        self.platform = QComboBox(); self.platform.addItems(["PlayStation 5 / PS5 Pro / PS4", "Xbox Series X|S", "Nintendo Switch / Switch OLED / Switch 2", "ПК-источник"])
        form.addRow("Платформа", self.platform)
        self.device = QComboBox(); form.addRow("Аудиоустройство", self.device)
        self.refresh_button = QPushButton("Обновить устройства"); self.refresh_button.clicked.connect(self.refresh_devices)
        form.addRow("Список устройств", self.refresh_button)
        self.note = QLabel(); self.note.setWordWrap(True); self.note.setStyleSheet("color:#aab7c8; font-weight:400;")
        form.addRow("Подсказка", self.note)
        source_layout.addWidget(source_box)

        test_box = QGroupBox("Проверка захвата звука Windows")
        test_layout = QVBoxLayout(test_box)
        meter_row = QHBoxLayout(); meter_row.addWidget(QLabel("Уровень входящего звука"))
        self.meter = QProgressBar(); self.meter.setRange(0, 100); self.meter.setValue(0); self.meter.setFormat("%p%")
        meter_row.addWidget(self.meter, 1); test_layout.addLayout(meter_row)
        self.capture_info = QLabel("Захват не запущен. Включите звук в игре и нажмите «Тест записи».")
        self.capture_info.setStyleSheet("color:#aab7c8;"); test_layout.addWidget(self.capture_info)
        buttons = QHBoxLayout()
        self.start = QPushButton("Тест записи звука"); self.start.clicked.connect(self.start_capture)
        self.stop = QPushButton("Остановить запись"); self.stop.setEnabled(False); self.stop.setStyleSheet("background:#394454"); self.stop.clicked.connect(self.stop_capture)
        buttons.addWidget(self.start); buttons.addWidget(self.stop); test_layout.addLayout(buttons)

        live_title = QLabel("Автоматическая озвучка реплик")
        live_title.setStyleSheet("color:#8eb8ff; font-weight:700; margin-top:8px;")
        test_layout.addWidget(live_title)
        live_buttons = QHBoxLayout()
        self.start_live_button = QPushButton("Запустить автоматический перевод и озвучку")
        self.start_live_button.clicked.connect(self.start_live_dubbing)
        self.stop_live_button = QPushButton("Остановить озвучку")
        self.stop_live_button.setEnabled(False)
        self.stop_live_button.setStyleSheet("background:#394454")
        self.stop_live_button.clicked.connect(self.stop_live_dubbing)
        live_buttons.addWidget(self.start_live_button)
        live_buttons.addWidget(self.stop_live_button)
        test_layout.addLayout(live_buttons)
        self.duck_checkbox = QCheckBox("Приглушать звук игры во время русской озвучки")
        self.duck_checkbox.setChecked(True)
        test_layout.addWidget(self.duck_checkbox)
        self.live_status = QLabel("Для запуска установите модель Argos EN → RU и голосовую модель.")
        self.live_status.setWordWrap(True)
        self.live_status.setStyleSheet("color:#aab7c8;")
        test_layout.addWidget(self.live_status)

        source_layout.addWidget(test_box); source_layout.addStretch(1)

        asr_box = QGroupBox("Распознавание речи — Whisper")
        asr_layout = QVBoxLayout(asr_box)
        asr_buttons = QHBoxLayout()
        self.transcribe_button = QPushButton("Распознать последнюю запись")
        self.transcribe_button.setEnabled(False)
        self.transcribe_button.clicked.connect(self.transcribe_last_recording)
        asr_buttons.addWidget(self.transcribe_button)
        self.asr_status = QLabel("Сначала сделайте тестовую запись звука.")
        asr_buttons.addWidget(self.asr_status, 1)
        asr_layout.addLayout(asr_buttons)
        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText("Здесь появится распознанная речь из игры...")
        self.transcript.setMaximumHeight(130)
        asr_layout.addWidget(self.transcript)
        translate_layout_page.addWidget(asr_box)

        translation_box = QGroupBox("Перевод на русский — Argos Translate")
        translation_layout = QVBoxLayout(translation_box)
        translation_buttons = QHBoxLayout()
        self.install_translation_button = QPushButton("Установить модель перевода EN → RU")
        self.install_translation_button.clicked.connect(self.install_translation_model)
        self.translate_button = QPushButton("Перевести распознанный текст")
        self.translate_button.setEnabled(False)
        self.translate_button.clicked.connect(self.translate_last_text)
        translation_buttons.addWidget(self.install_translation_button)
        translation_buttons.addWidget(self.translate_button)
        translation_layout.addLayout(translation_buttons)
        self.translation_status = QLabel("Для первого использования установите модель EN → RU. После загрузки перевод работает локально.")
        self.translation_status.setWordWrap(True)
        translation_layout.addWidget(self.translation_status)
        self.translation_text = QTextEdit()
        self.translation_text.setReadOnly(True)
        self.translation_text.setPlaceholderText("Здесь появится перевод на русский…")
        self.translation_text.setMaximumHeight(110)
        translation_layout.addWidget(self.translation_text)
        translate_layout_page.addWidget(translation_box); translate_layout_page.addStretch(1)

        subtitle_box = QGroupBox("Озвучка русских экранных субтитров — OCR + Piper")
        subform = QFormLayout(subtitle_box)
        self.select_region_button = QPushButton("Выделить область субтитров мышью")
        self.select_region_button.clicked.connect(self.begin_region_selection)
        subform.addRow("Выбор области", self.select_region_button)
        self.selected_region_label = QLabel("Автоматический поиск субтитров в нижней центральной части экрана. Ручное выделение необязательно.")
        self.selected_region_label.setWordWrap(True)
        subform.addRow("Выбранная область", self.selected_region_label)
        region_row = QHBoxLayout()
        self.sub_x = QSpinBox(); self.sub_x.setRange(0, 10000); self.sub_x.setValue(0)
        self.sub_y = QSpinBox(); self.sub_y.setRange(0, 10000); self.sub_y.setValue(0)
        self.sub_w = QSpinBox(); self.sub_w.setRange(0, 10000); self.sub_w.setValue(0)
        self.sub_h = QSpinBox(); self.sub_h.setRange(0, 10000); self.sub_h.setValue(0)
        for label, widget in [("X", self.sub_x), ("Y", self.sub_y), ("Ширина", self.sub_w), ("Высота", self.sub_h)]:
            region_row.addWidget(QLabel(label)); region_row.addWidget(widget)
        subform.addRow("Область экрана (0 = авто)", region_row)
        sub_buttons = QHBoxLayout()
        self.start_subtitle_button = QPushButton("Запустить распознавание и озвучку русских субтитров")
        self.start_subtitle_button.clicked.connect(self.start_subtitle_translation)
        self.stop_subtitle_button = QPushButton("Остановить")
        self.stop_subtitle_button.setEnabled(False)
        self.stop_subtitle_button.setStyleSheet("background:#394454")
        self.stop_subtitle_button.clicked.connect(self.stop_subtitle_translation)
        sub_buttons.addWidget(self.start_subtitle_button); sub_buttons.addWidget(self.stop_subtitle_button)
        subform.addRow("Управление", sub_buttons)
        self.subtitle_status = QLabel("Автоматически ищет русские субтитры в нижней части экрана и озвучивает только найденные реплики. Whisper и перевод не используются. Для озвучки установите русскую голосовую модель.")
        self.subtitle_status.setWordWrap(True)
        subform.addRow("Состояние", self.subtitle_status)
        subtitle_layout.addWidget(subtitle_box)
        subtitle_layout.addStretch(1)

        settings = QGroupBox("Русская нейроозвучка — Silero / Piper"); grid = QVBoxLayout(settings)
        row = QHBoxLayout(); row.addWidget(QLabel("Язык оригинала"))
        self.lang = QComboBox(); self.lang.addItems(["Автоопределение", "Английский", "Немецкий", "Французский", "Японский", "Китайский", "Испанский"])
        row.addWidget(self.lang); row.addSpacing(20); row.addWidget(QLabel("Голос"))
        self.voice = QComboBox(); self.voice.addItem("Русский — женский (Xenia / Irina)", "female"); self.voice.addItem("Русский — мужской (Aidar / Dmitri)", "male")
        row.addWidget(self.voice); grid.addLayout(row)
        tts_buttons = QHBoxLayout()
        self.install_voices_button = QPushButton("Установить голосовую модель")
        self.install_voices_button.clicked.connect(self.install_piper_voice)
        self.speak_button = QPushButton("Озвучить русский перевод")
        self.speak_button.setEnabled(False)
        self.speak_button.clicked.connect(self.speak_translation)
        tts_buttons.addWidget(self.install_voices_button); tts_buttons.addWidget(self.speak_button)
        grid.addLayout(tts_buttons)
        self.tts_status = QLabel("При наличии Silero используется он; Piper остаётся резервным вариантом. Модель загружается один раз.")
        self.tts_status.setWordWrap(True); grid.addWidget(self.tts_status)
        for label, default in [("Громкость оригинала", 35), ("Громкость русской озвучки", 100)]:
            r = QHBoxLayout(); r.addWidget(QLabel(label)); slider = QSlider(Qt.Horizontal); slider.setRange(0,100); slider.setValue(default); r.addWidget(slider); grid.addLayout(r)
        voice_layout.addWidget(settings); voice_layout.addStretch(1)

        logbox = QGroupBox("Журнал работы"); loglayout = QVBoxLayout(logbox)
        self.log = QTextEdit(); self.log.setReadOnly(True); self.log.setPlainText("LiveDub RU 0.10.9 — захват WASAPI, Whisper, Argos EN → RU и TTS.\nПри первом распознавании модель small скачивается автоматически (около 500 МБ).")
        loglayout.addWidget(self.log); log_layout_page.addWidget(logbox)
        page.setMinimumWidth(0)
        page.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCentralWidget(page)
        self.setStatusBar(QStatusBar()); self.statusBar().showMessage("0.10.0 — голосовой перевод и экранные субтитры, защита от повторов и приглушение оригинала")
        self.update_source_ui()

    def begin_region_selection(self):
        if self.subtitle_worker and self.subtitle_worker.isRunning():
            self.subtitle_status.setText("Сначала остановите перевод субтитров, затем измените область.")
            return
        self.hide()
        self.region_selector = ScreenRegionSelector()
        self.region_selector.selected.connect(self.on_region_selected)
        self.region_selector.cancelled.connect(self.on_region_selection_cancelled)
        self.region_selector.show()
        self.region_selector.activateWindow()
        self.region_selector.setFocus()

    def on_region_selected(self, x, y, width, height):
        self.sub_x.setValue(x)
        self.sub_y.setValue(y)
        self.sub_w.setValue(width)
        self.sub_h.setValue(height)
        self.selected_region_label.setText(
            f"Выбрана область: X={x}, Y={y}, ширина={width}, высота={height} пикс."
        )
        self.show()
        self.raise_()
        self.activateWindow()
        self.subtitle_status.setText("Область субтитров выбрана. Теперь можно запускать перевод.")

    def on_region_selection_cancelled(self):
        self.show()
        self.raise_()
        self.activateWindow()
        self.subtitle_status.setText("Выделение отменено. Предыдущая область сохранена.")

    def start_subtitle_translation(self):
        if self.subtitle_worker and self.subtitle_worker.isRunning():
            return
        region = {
            "left": self.sub_x.value(), "top": self.sub_y.value(),
            "width": self.sub_w.value(), "height": self.sub_h.value(),
        }
        # Subtitle-only mode must not run the Whisper/live-audio pipeline.
        if self.live_worker and self.live_worker.isRunning():
            self.stop_live_dubbing()
        device_name = self.device.currentText() if self.device.count() else None
        self.subtitle_worker = SubtitleOCRWorker(
            region=region, interval=0.12, audio_device=device_name,
            voice_name=self.voice.currentData(), speak=True
        )
        self.subtitle_worker.status.connect(self.subtitle_status.setText)
        self.subtitle_worker.speaking.connect(self.subtitle_status.setText)
        self.subtitle_worker.subtitle.connect(self.on_subtitle_translated)
        self.subtitle_worker.finished.connect(self.on_subtitle_worker_finished)
        self.subtitle_worker.start()
        self.start_subtitle_button.setEnabled(False)
        self.stop_subtitle_button.setEnabled(True)
        self.log_line("Запущен автоматический поиск русских субтитров (опрос экрана с интервалом 0,12 с) и озвучка подтверждённых субтитров в отдельном потоке.")

    def on_subtitle_worker_finished(self):
        self.start_subtitle_button.setEnabled(True)
        self.stop_subtitle_button.setEnabled(False)

    def stop_subtitle_translation(self):
        if self.subtitle_worker and self.subtitle_worker.isRunning():
            self.subtitle_worker.stop()
            self.subtitle_worker.wait(2500)
        self.start_subtitle_button.setEnabled(True)
        self.stop_subtitle_button.setEnabled(False)
        self.subtitle_overlay.hide()
        self.subtitle_status.setText("Перевод субтитров остановлен.")
        self.log_line("Остановлен OCR-перевод субтитров.")

    def on_subtitle_translated(self, original, translated):
        # Recognized text is sent to TTS only; no subtitle text is displayed.
        self.subtitle_overlay.hide()

    def log_line(self, text):
        self.log.append(f"[{datetime.now():%H:%M:%S}] {text}")

    def refresh_devices(self):
        current = self.device.currentText() if hasattr(self, 'device') else ""
        self.device.clear()
        try:
            names = WasapiLoopbackCapture.list_devices()
            if not names:
                self.device.addItem("WASAPI loopback-устройства не найдены")
            else:
                self.device.addItems(names)
                if current in names:
                    self.device.setCurrentText(current)
                default = WasapiLoopbackCapture.default_device_name()
                if default in names and not current:
                    self.device.setCurrentText(default)
            self.log_line(f"Найдено loopback-устройств: {len(names)}")
        except Exception as exc:
            self.device.addItem("Не удалось получить список устройств")
            self.log_line(f"Ошибка перечисления аудиоустройств: {exc}")
        self.update_source_ui()

    def update_source_ui(self, *_):
        mode = self.mode.currentData()
        remote = mode == "remote_play"; capture = mode == "capture_card"
        self.client.setEnabled(remote); self.platform.setEnabled(remote or capture)
        self.device.setEnabled(mode == "pc")
        self.refresh_button.setEnabled(mode == "pc")
        if mode == "pc":
            self.note.setText("Захватывается звук, который Windows воспроизводит через выбранные колонки/наушники. Для теста включите звук в игре. Отдельный захват процесса игры добавим следующим этапом.")
        elif remote:
            self.note.setText("Пока используйте системный режим ПК и выберите выход, на который направлен звук Remote Play. Выделенный захват процесса будет добавлен отдельно.")
        else:
            self.note.setText("Пока выберите системный выход Windows, куда поступает звук карты захвата. Прямое чтение аудиовхода карты будет добавлено отдельно.")

    def start_capture(self):
        if self.mode.currentData() != "pc":
            self.log_line("Тестовая реализация 0.5.0 пока поддерживает системный звук ПК. Выберите режим ПК.")
            return
        device = self.device.currentText()
        if not device or device.startswith("Не удалось") or device.startswith("WASAPI"):
            self.log_line("Сначала обновите список и выберите аудиоустройство Windows.")
            return
        output = Path(__file__).resolve().parents[3] / "recordings" / f"audio_test_{datetime.now():%Y%m%d_%H%M%S}.wav"
        try:
            self.capture = WasapiLoopbackCapture(device=device, sample_rate=48000, channels=2)
            self.capture.start(output)
            self.start.setEnabled(False); self.stop.setEnabled(True)
            self.capture_info.setText(f"Идёт запись: {output}")
            self.statusBar().showMessage("Захват системного звука активен")
            self.log_line(f"Начат WASAPI loopback: {device}")
        except Exception as exc:
            self.capture = None
            self.log_line(f"Не удалось запустить захват: {exc}")

    def update_meter(self):
        if self.capture:
            level = self.capture.level
            self.meter.setValue(int(level * 100))
            if self.capture.error:
                self.log_line(f"Ошибка аудиозахвата: {self.capture.error}")
                self.stop_capture()

    def stop_capture(self):
        if not self.capture:
            return
        path = self.capture.stop()
        frames = self.capture.frames_captured
        error = self.capture.error
        self.capture = None
        self.start.setEnabled(True); self.stop.setEnabled(False); self.meter.setValue(0)
        if error:
            self.capture_info.setText(f"Запись прервана: {error}")
        else:
            seconds = frames / 48000
            self.last_recording = path
            self.transcribe_button.setEnabled(bool(path and Path(path).exists() and seconds > 0.5))
            self.capture_info.setText(f"Запись сохранена: {path} ({seconds:.1f} сек.)")
            self.log_line(f"Запись сохранена: {path} — {seconds:.1f} сек.")
        self.statusBar().showMessage("Захват остановлен")


    def start_live_dubbing(self):
        if self.subtitle_worker and self.subtitle_worker.isRunning():
            self.live_status.setText("Сначала остановите режим «Только субтитры». Два режима одновременно не запускаются.")
            return
        if self.mode.currentData() != "pc":
            self.live_status.setText("В этой версии автоматическая озвучка работает через системный звук ПК. Для Remote Play выберите режим ПК и устройство вывода Remote Play.")
            return
        if self.live_worker and self.live_worker.isRunning():
            return
        device = self.device.currentText()
        if not device or device.startswith("Не удалось") or device.startswith("WASAPI"):
            self.live_status.setText("Сначала выберите действующее WASAPI loopback-устройство.")
            return
        language_index = self.lang.currentIndex()
        language_map = {1: "en", 2: "de", 3: "fr", 4: "ja", 5: "zh", 6: "es"}
        language = language_map.get(language_index)
        # Argos EN→RU is the installed MVP language pair. Auto-detection is allowed,
        # but non-English speech is reported and skipped rather than mistranslated.
        self.start_live_button.setEnabled(False)
        self.stop_live_button.setEnabled(True)
        self.live_status.setText("Подготовка моделей и запуск непрерывного захвата…")
        self.live_worker = LiveDubbingWorker(
            device_name=device,
            voice_name=self.voice.currentData(),
            language=language,
            chunk_seconds=2.4,
            silence_seconds=0.24,
            duck_original=self.duck_checkbox.isChecked(),
            duck_level=0.22,
        )
        self.live_worker.status.connect(self.live_status.setText)
        self.live_worker.transcript.connect(lambda text: self.log_line("Речь: " + text))
        self.live_worker.translated.connect(lambda text: self.log_line("Перевод: " + text))
        self.live_worker.failed.connect(self.on_live_dubbing_failed)
        self.live_worker.finished.connect(self.on_live_dubbing_finished)
        self.live_worker.start()
        self.log_line("Запущен режим автоматического перевода и озвучки.")

    def stop_live_dubbing(self):
        if self.live_worker and self.live_worker.isRunning():
            self.live_status.setText("Останавливаю автоматическую озвучку…")
            self.live_worker.stop()
            self.stop_live_button.setEnabled(False)

    def on_live_dubbing_failed(self, error):
        self.live_status.setText("Не удалось запустить или продолжить автоматическую озвучку. Подробности в журнале.")
        self.log_line(f"Ошибка автоматической озвучки: {error}")
        self.start_live_button.setEnabled(True)
        self.stop_live_button.setEnabled(False)

    def on_live_dubbing_finished(self):
        self.start_live_button.setEnabled(True)
        self.stop_live_button.setEnabled(False)
        if self.live_status.text().startswith("Останавливаю"):
            self.live_status.setText("Автоматическая озвучка остановлена.")
        self.log_line("Режим автоматической озвучки завершён.")

    def transcribe_last_recording(self):
        if not self.last_recording or not Path(self.last_recording).exists():
            self.log_line("Сначала запишите звук игры.")
            return
        if self.asr_worker and self.asr_worker.isRunning():
            return
        language_index = self.lang.currentIndex()
        language_map = {1: "en", 2: "de", 3: "fr", 4: "ja", 5: "zh", 6: "es"}
        language = language_map.get(language_index)
        self.transcribe_button.setEnabled(False)
        self.asr_status.setText("Распознавание... При первом запуске загружается модель Whisper small.")
        self.transcript.clear()
        self.log_line("Запущено локальное распознавание Whisper small (CPU int8); WAV декодируется напрямую.")
        self.asr_worker = TranscriptionWorker(self.last_recording, language)
        self.asr_worker.finished_text.connect(self.on_transcription_done)
        self.asr_worker.failed.connect(self.on_transcription_failed)
        self.asr_worker.start()

    def on_transcription_done(self, text):
        self.transcript.setPlainText(text)
        self.last_transcript = text.split("Распознанный текст:\n", 1)[-1].strip()
        self.translate_button.setEnabled(bool(self.last_transcript))
        self.asr_status.setText("Распознавание завершено")
        self.transcribe_button.setEnabled(True)
        self.log_line("Whisper завершил распознавание.")

    def on_transcription_failed(self, error):
        self.asr_status.setText("Ошибка распознавания — подробности в журнале")
        self.transcribe_button.setEnabled(True)
        self.log_line(f"Ошибка Whisper: {error}")


    def install_translation_model(self):
        if self.translation_worker and self.translation_worker.isRunning():
            return
        self.install_translation_button.setEnabled(False)
        self.translate_button.setEnabled(False)
        self.translation_status.setText("Подготовка модели перевода… Для первой загрузки нужен интернет.")
        self.translation_worker = TranslationWorker(install_only=True)
        self.translation_worker.status.connect(self.translation_status.setText)
        self.translation_worker.done.connect(self.on_translation_model_installed)
        self.translation_worker.failed.connect(self.on_translation_failed)
        self.translation_worker.start()
        self.log_line("Начата установка локальной модели перевода EN → RU.")

    def on_translation_model_installed(self, message):
        self.install_translation_button.setEnabled(True)
        self.translate_button.setEnabled(bool(self.last_transcript))
        self.translation_status.setText(message)
        self.log_line(message)

    def translate_last_text(self):
        if not self.last_transcript:
            self.translation_status.setText("Сначала распознайте запись Whisper.")
            return
        if self.translation_worker and self.translation_worker.isRunning():
            return
        self.translate_button.setEnabled(False)
        self.translation_status.setText("Перевод…")
        self.translation_worker = TranslationWorker(text=self.last_transcript)
        self.translation_worker.status.connect(self.translation_status.setText)
        self.translation_worker.done.connect(self.on_translation_done)
        self.translation_worker.failed.connect(self.on_translation_failed)
        self.translation_worker.start()
        self.log_line("Запущен локальный перевод EN → RU.")

    def on_translation_done(self, translated):
        self.translation_text.setPlainText(translated)
        self.last_translated = translated
        self.speak_button.setEnabled(bool(translated.strip()))
        self.translation_status.setText("Перевод завершён.")
        self.translate_button.setEnabled(True)
        self.log_line("Argos Translate завершил перевод.")

    def on_translation_failed(self, error):
        self.install_translation_button.setEnabled(True)
        self.translate_button.setEnabled(bool(self.last_transcript))
        self.translation_status.setText("Ошибка перевода — подробности в журнале.")
        self.log_line(f"Ошибка Argos Translate: {error}")

    def install_piper_voice(self):
        if self.tts_worker and self.tts_worker.isRunning(): return
        self.install_voices_button.setEnabled(False); self.speak_button.setEnabled(False)
        self.tts_status.setText("Подготовка голосовой модели… Для первой загрузки Silero нужен интернет.")
        self.tts_worker = TTSWorker("install", voice=self.voice.currentData())
        self.tts_worker.status.connect(self.tts_status.setText)
        self.tts_worker.done.connect(self.on_tts_done)
        self.tts_worker.failed.connect(self.on_tts_failed)
        self.tts_worker.start()
        self.log_line("Начата установка голоса.")

    def speak_translation(self):
        if not self.last_translated.strip():
            self.tts_status.setText("Сначала выполните перевод на русский."); return
        if self.tts_worker and self.tts_worker.isRunning(): return
        self.install_voices_button.setEnabled(False); self.speak_button.setEnabled(False)
        self.tts_status.setText("Подготовка русской нейроозвучки…")
        self.tts_worker = TTSWorker("speak", voice=self.voice.currentData(), text=self.last_translated, volume=1.0)
        self.tts_worker.status.connect(self.tts_status.setText)
        self.tts_worker.done.connect(self.on_tts_done)
        self.tts_worker.failed.connect(self.on_tts_failed)
        self.tts_worker.start()
        self.log_line("Запущен синтез и воспроизведение Piper.")

    def on_tts_done(self, message):
        self.install_voices_button.setEnabled(True)
        self.speak_button.setEnabled(bool(self.last_translated.strip()))
        self.tts_status.setText(message); self.log_line(message)

    def on_tts_failed(self, error):
        self.install_voices_button.setEnabled(True)
        self.speak_button.setEnabled(bool(self.last_translated.strip()))
        self.tts_status.setText("Ошибка синтеза — подробности в журнале.")
        self.log_line(f"Ошибка TTS: {error}")

    def closeEvent(self, event):
        self.stop_capture()
        if self.subtitle_worker and self.subtitle_worker.isRunning():
            self.subtitle_worker.stop()
            self.subtitle_worker.wait(2500)
        self.subtitle_overlay.hide()
        if self.live_worker and self.live_worker.isRunning():
            self.live_worker.stop()
            self.live_worker.wait(3000)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv); app.setStyleSheet(STYLE)
    window = MainWindow(); window.show()
    return app.exec()
