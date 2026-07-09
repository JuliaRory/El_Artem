import json
import os

import pyqtgraph as pg
from PyQt5.QtCore import QTimer, QThread, QUrl, pyqtSignal
from PyQt5.QtGui import QIcon
from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
from PyQt5.QtWidgets import (
    QMainWindow,
    QWidget,
    QGridLayout,
    QPushButton,
    QLabel,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QVBoxLayout,
    QGroupBox,
    QSizePolicy,
    QScrollArea,
    QLineEdit,
    QFileDialog,
    QMessageBox,
)


from pylsl import StreamInlet, resolve_streams, StreamInfo, StreamOutlet, resolve_byprop
import time, random
from h5py import File
from numpy import diff, arange, array, full, sum, tile, newaxis, vstack, linspace, pi, sin
from scipy.signal import iirnotch, tf2sos, butter, sosfilt, sosfilt_zi

from collections import deque
import copy
from math import ceil

WIDTH_SET, HEIGHT_SET = 1500, 900

# === Генератор LSL-потока ===
class LSLGenerator(QThread):
    def __init__(self, stream_name='TestStream', stream_type='EEG', channels=69, rate=1000, freq=1):
        super().__init__()
        self.running = False
        self.stream_name = stream_name
        self.stream_type = stream_type
        self.channels = channels
        self.rate = rate
        self.rate = rate
        self.freq = freq  # базовая частота синусоиды (Гц)
        self.phase_offsets = linspace(0, pi, channels)  # фазы каналов (для разнообразия)

    def run(self):
        info = StreamInfo(self.stream_name, self.stream_type, self.channels, self.rate, 'float32', 'test_id')
        outlet = StreamOutlet(info)
        self.running = True

        dt = 1.0 / self.rate
        t = 0.0

        print(f"[GENERATOR] Поток '{self.stream_name}' запущен ({self.channels} каналов, {self.rate} Гц)")

        while self.running:
            sample = sin(2 * pi * self.freq * t + self.phase_offsets) / 100
            outlet.push_sample(sample.tolist())
            
            t += dt 
            time.sleep(dt)

        print("[GENERATOR] Поток остановлен")

    def stop(self):
        self.running = False
        self.wait()


# === Приёмник LSL-потока ===
class LSLReceiver(QThread):
    new_sample = pyqtSignal(list)  # сигнал → GUI

    def __init__(self, stream_name='TestStream'):
        super().__init__()
        self.stream_name = stream_name
        self.running = False

    def run(self):
        streams = resolve_streams()
        print("Найденные потоки:")
        for s in streams:
            print(f"  {s.name()} | {s.type()} | {s.channel_count()}")

        print(f"[RECEIVER] Ожидаю поток '{self.stream_name}'...")
        streams = resolve_byprop('name', self.stream_name, timeout=10)      # ищет среди объявленных потоков тот, у которого имя self.stream_name
        if not streams:
            print(f"[RECEIVER] Поток '{self.stream_name}' не найден!")
            return

        inlet = StreamInlet(streams[0]) # подключается к потоку и создаёт внутренний буфер
        print(f"[RECEIVER] Подключён к '{self.stream_name}'")

        self.running = True
        while self.running:
            sample, ts = inlet.pull_sample(timeout=1.0) # достаёт один сэмпл и время (с точностью до мс) с частотой = частотой дискретизации устройства
            if sample:
                self.new_sample.emit(sample)    # посылает сигнал (что приводит к активации всех связанных функций)

        print("[RECEIVER] Поток остановлен")

    def stop(self):
        self.running = False
        self.wait()


# === Главное окно PyQt ===
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LSL Generator + Receiver")

        self.label = QLabel("Нет данных", self)
        self.btn_start = QPushButton("▶ Запустить LSL", self)
        self.btn_stop = QPushButton("⏹ Остановить LSL", self)
        self.btn_stop.setEnabled(False)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.btn_start)
        layout.addWidget(self.btn_stop)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.generator = None
        self.receiver = None

        self.btn_start.clicked.connect(self.start_lsl)
        self.btn_stop.clicked.connect(self.stop_lsl)

    def start_lsl(self):
        # Генератор
        self.generator = LSLGenerator(stream_name='MyEEG', rate=1000)
        self.generator.start()

        # Приёмник
        self.receiver = LSLReceiver(stream_name='MyEEG')
        self.receiver.new_sample.connect(self.update_label)
        self.receiver.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.label.setText("LSL потоки запущены...")

    def stop_lsl(self):
        if self.receiver:
            self.receiver.stop()
        if self.generator:
            self.generator.stop()

        self.receiver = None
        self.generator = None

        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.label.setText("LSL потоки остановлены.")

    def update_label(self, sample):
        # Отображаем первые три канала
        self.label.setText(f"Последний сэмпл: {sample[:3]}")



class ArtemMainWindow(QWidget):
    def __init__(self, dispatcher=None, settings=None):
        super().__init__()
        if settings is None:
            raise Exception("No settings are provided.")
        self.params = settings
        self.settings_path = os.path.abspath(self.params.get("_settings_path", "settings.json"))
        self._suppress_auto_save = False
        self.auto_save_timer = QTimer(self)
        self.auto_save_timer.setSingleShot(True)
        self.auto_save_timer.timeout.connect(self.save_last_settings)
        self.refresh_state_from_params()
        self.audio_player = QMediaPlayer(self)
        self.audio_player.stateChanged.connect(self.update_audio_buttons)

        self.setWindowTitle(self.window_settings.get("title", "EMG monitoring"))
        self.setWindowIcon(QIcon(self.window_settings.get("icon", r"./resources/icon.png")))
        self.apply_style()

        if dispatcher is not None:              # RESONANCE STREAM
            self.dispatcher = dispatcher
            if isinstance(self.dispatcher, (list, tuple)):
                self.dispatcher[0].set_callback(self.get_data_nvx)
            else:
                self.dispatcher.set_callback(self.get_data_nvx)
        elif settings["stream_mode"] == 'LSL':  # NEOREC STREAM
            self.data = []         # list для накопления сэмплов

        self.t1 = time.perf_counter()
        # self.setObjectName('MainWindow')
        # self.setStyleSheet("#MainWindow{background-image:url(./resources/background_cats.png);")
        # palette = QtGui.QPalette()
        # palette.setBrush(QtGui.QPalette.Background, QtGui.QBrush(QtGui.QImage(r"../resources/background_cats2.png")))
        # self.setPalette(palette)

        # self.pallete = QtGui.QPalette()
        # self.pallete.setColor(QtGui.QPalette.Background, QtCore.Qt.white)

        # self.opacity_effect = QtWidgets.QGraphicsOpacityEffect() 
        # self.opacity_effect.setOpacity(0.7)
        # self.setGraphicsEffect(self.opacity_effect) 

        self.reset_runtime_buffers(fill_zeros=True)

        self.timestamp = 0
        
        self.resize(self.window_settings.get("width", WIDTH_SET), self.window_settings.get("height", HEIGHT_SET))
        self.show_window()
        if settings["stream_mode"] == 'LSL':
            self.start_lsl_receiver()
        

    def refresh_state_from_params(self):
        self.window_settings = self.params.get("window", {})
        self.params["Fs"] = max(1, int(self.params.get("Fs", 500)))
        self.params["time_range_ms"] = int(self.params.get("time_range_ms", 6000))
        self.params["LSL_stream_name"] = str(self.params.get("LSL_stream_name", "NVX136_Data")).strip() or "NVX136_Data"
        self.plot_settings = self._prepare_plot_settings()
        self.plot_count = len(self.plot_settings)

        scale_defaults = self.params.get("scale", {})
        self.max_value = scale_defaults.get("max_value", 2)
        self.min_value = scale_defaults.get("min_value", -2)
        self.scale_offset = scale_defaults.get("scale_offset", 0)
        self.scale_factor = scale_defaults.get("scale_factor", 0)
        self.time_range_emg = self.params["time_range_ms"]
        signal_settings = self.params.get("signal", {})
        filter_settings = self.params.get("filters", {})
        notch_settings = filter_settings.get("notch", {})
        butter_settings = filter_settings.get("butterworth", {})
        self.sound_path = str(self.params.get("sound_path", "sound.mp3")).strip() or "sound.mp3"

        self.time_range_clf = signal_settings.get("time_range_clf_ms", 5000)
        self.notch_fr = max(0, int(notch_settings.get("frequency_hz", 50)))
        self.notch_width = max(1, int(notch_settings.get("width_hz", 1)))
        self.butter_order = max(0, int(butter_settings.get("order", 4)))
        self.butter_lower_fr = max(0, int(butter_settings.get("lower_hz", 5)))
        self.butter_upper_fr = max(0, int(butter_settings.get("upper_hz", 150)))

        self.show_raw_emg = filter_settings.get("show_raw_emg", False)
        self.show_tkeo_emg = filter_settings.get("show_tkeo_emg", True)
        self.use_notch = notch_settings.get("enabled", True)
        self.use_butter = butter_settings.get("enabled", True)
        self.use_butter_lower = butter_settings.get("use_lower", True)
        self.use_butter_upper = butter_settings.get("use_upper", True)


    def reset_runtime_buffers(self, fill_zeros=False):
        self.ts_step_ms = max(1, int(1000 / self.params["Fs"]))
        maxlen = int(self.params["time_range_ms"] * self.params["Fs"] / 1000)
        self.reset_plot_buffers(maxlen=maxlen, fill_zeros=fill_zeros)


    def start_lsl_receiver(self):
        if self.params.get("stream_mode") != "LSL":
            return
        self.receiver = LSLReceiver(stream_name=self.params["LSL_stream_name"])
        self.receiver.new_sample.connect(self.get_data_lsl)
        self.receiver.start()


    def stop_lsl_receiver(self):
        if hasattr(self, "receiver") and self.receiver is not None:
            self.receiver.stop()
            self.receiver = None


    def restart_lsl_receiver(self):
        if self.params.get("stream_mode") != "LSL":
            return
        self.stop_lsl_receiver()
        if hasattr(self, "data"):
            self.data = []
        self.start_lsl_receiver()


    def _prepare_plot_settings(self):
        raw_plots = self.params.get("plots", [])
        legacy_channels = self.params.get("EMG_channels", [])
        requested_count = self.params.get("plots_count", len(raw_plots) or max(1, len(legacy_channels) // 2) or 2)
        requested_count = max(1, min(10, int(requested_count)))

        prepared = []
        for i in range(requested_count):
            raw_plot = raw_plots[i] if i < len(raw_plots) else {}
            legacy_pair = legacy_channels[2 * i: 2 * i + 2]
            channels = raw_plot.get("channels", legacy_pair if len(legacy_pair) == 2 else [65, 66])
            if len(channels) != 2:
                channels = [65, 66]

            prepared.append({
                "title": raw_plot.get("title", self.params.get("default_plot_title", "APB")),
                "channels": [int(channels[0]), int(channels[1])],
                "scale_factor": int(raw_plot.get("scale_factor", self.params.get("scale", {}).get("scale_factor", 0))),
                "min_value": raw_plot.get("min_value", self.params.get("scale", {}).get("min_value", -2)),
                "max_value": raw_plot.get("max_value", self.params.get("scale", {}).get("max_value", 2)),
            })
        return prepared


    def default_plot_settings(self, index):
        scale_defaults = self.params.get("scale", {})
        return {
            "title": self.params.get("default_plot_title", "APB"),
            "channels": [65, 66],
            "scale_factor": int(scale_defaults.get("scale_factor", 0)),
            "min_value": scale_defaults.get("min_value", -2),
            "max_value": scale_defaults.get("max_value", 2),
        }


    def sync_plot_params(self):
        self.params["plots_count"] = self.plot_count
        self.params["plots"] = self.plot_settings


    def collect_current_settings(self):
        self.sync_plot_params()
        self.params["Fs"] = max(1, int(self.params.get("Fs", 500)))
        self.params["time_range_ms"] = int(self.time_range_emg)
        if hasattr(self, "edit_lsl_stream_name"):
            value = self.edit_lsl_stream_name.text().strip()
            self.params["LSL_stream_name"] = value or self.params["LSL_stream_name"]
        if hasattr(self, "edit_sound_path"):
            self.sound_path = self.edit_sound_path.text().strip() or "sound.mp3"
        self.params["sound_path"] = self.sound_path

        self.params.setdefault("window", {})
        self.params["window"]["width"] = self.width()
        self.params["window"]["height"] = self.height()

        self.params["filters"] = {
            "show_raw_emg": self.check_box_show_emg.isChecked() if hasattr(self, "check_box_show_emg") else self.show_raw_emg,
            "show_tkeo_emg": self.check_box_show_tkeo_emg.isChecked() if hasattr(self, "check_box_show_tkeo_emg") else self.show_tkeo_emg,
            "notch": {
                "enabled": self.check_box_notch.isChecked() if hasattr(self, "check_box_notch") else self.use_notch,
                "frequency_hz": int(self.notch_fr),
                "width_hz": int(self.notch_width),
            },
            "butterworth": {
                "enabled": self.check_box_butter.isChecked() if hasattr(self, "check_box_butter") else self.use_butter,
                "order": int(self.butter_order),
                "lower_hz": int(self.butter_lower_fr),
                "upper_hz": int(self.butter_upper_fr),
                "use_lower": self.check_box_lower_fr.isChecked() if hasattr(self, "check_box_lower_fr") else self.use_butter_lower,
                "use_upper": self.check_box_upper_fr.isChecked() if hasattr(self, "check_box_upper_fr") else self.use_butter_upper,
            },
        }

        signal_settings = self.params.setdefault("signal", {})
        for obsolete_key in ("threshold", "probability_threshold", "extra_samples", "offline_interval_ms"):
            signal_settings.pop(obsolete_key, None)


    def schedule_save_settings(self):
        if self._suppress_auto_save:
            return
        self.collect_current_settings()
        self.auto_save_timer.start(500)


    def settings_for_json(self):
        self.collect_current_settings()
        settings = copy.deepcopy(self.params)
        settings.pop("_settings_path", None)
        return settings


    def save_settings_to_path(self, path, show_errors=True):
        try:
            with open(path, "w", encoding="utf-8") as settings_file:
                json.dump(self.settings_for_json(), settings_file, ensure_ascii=False, indent=4)
                settings_file.write("\n")
            return True
        except OSError as error:
            if show_errors:
                QMessageBox.warning(self, "Settings", f"Could not save settings:\n{error}")
            return False


    def save_last_settings(self):
        self.save_settings_to_path(self.settings_path, show_errors=False)


    def save_settings_clicked(self):
        self.auto_save_timer.stop()
        if self.save_settings_to_path(self.settings_path):
            QMessageBox.information(self, "Settings", "Settings saved.")


    def save_settings_as_clicked(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save settings", self.settings_path, "JSON files (*.json);;All files (*)")
        if not path:
            return
        self.settings_path = os.path.abspath(path)
        self.params["_settings_path"] = self.settings_path
        self.auto_save_timer.stop()
        if self.save_settings_to_path(self.settings_path):
            QMessageBox.information(self, "Settings", "Settings saved.")


    def load_settings_clicked(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load settings", self.settings_path, "JSON files (*.json);;All files (*)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as settings_file:
                settings = json.load(settings_file)
        except (OSError, json.JSONDecodeError) as error:
            QMessageBox.warning(self, "Settings", f"Could not load settings:\n{error}")
            return

        self.apply_loaded_settings(settings, path)
        QMessageBox.information(self, "Settings", "Settings loaded.")


    def apply_loaded_settings(self, settings, path):
        self._suppress_auto_save = True
        self.auto_save_timer.stop()
        self.stop_lsl_receiver()
        self.params = settings
        self.settings_path = os.path.abspath(path)
        self.params["_settings_path"] = self.settings_path
        self.audio_player.stop()
        self.refresh_state_from_params()
        self.setWindowTitle(self.window_settings.get("title", "EMG monitoring"))
        self.setWindowIcon(QIcon(self.window_settings.get("icon", r"./resources/icon.png")))
        self.resize(self.window_settings.get("width", WIDTH_SET), self.window_settings.get("height", HEIGHT_SET))
        self.reset_runtime_buffers(fill_zeros=True)
        self.timestamp = 0
        if hasattr(self, "data"):
            self.data = []

        self.create_app_settings()
        self.create_sound_settings()
        self.create_scale_settings()
        self.create_filter_settings()
        self.populate_settings_panel()
        self.create_filters()
        self.create_emg_graphs()
        self.populate_plots_layout()
        if self.params.get("stream_mode") == "LSL":
            self.start_lsl_receiver()
        self._suppress_auto_save = False


    def resize_plot_settings(self, count):
        count = max(1, min(10, int(count)))
        while len(self.plot_settings) < count:
            self.plot_settings.append(self.default_plot_settings(len(self.plot_settings)))
        if len(self.plot_settings) > count:
            self.plot_settings = self.plot_settings[:count]
        self.plot_count = count
        self.sync_plot_params()


    def reset_plot_buffers(self, maxlen=None, fill_zeros=False):
        if maxlen is None:
            maxlen = int(self.time_range_emg * self.params["Fs"] / 1000)
        values_count = maxlen if fill_zeros else 0
        zeros = [0 for _ in range(values_count)]
        self.ts = deque(range(0, int(self.time_range_emg), self.ts_step_ms), maxlen=maxlen) if fill_zeros else deque(maxlen=maxlen)
        self.emg = [deque(zeros, maxlen=maxlen) for _ in range(self.plot_count)]


    def clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child_layout = item.layout()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
            elif child_layout is not None:
                self.clear_layout(child_layout)


    def get_plot_grid(self):
        if self.plot_count <= 3:
            return 1, self.plot_count
        return 2, ceil(self.plot_count / 2)


    def get_plot_minimum_size(self):
        if self.plot_count == 1:
            return 820, 620
        if self.plot_count <= 3:
            return 360, 560
        if self.plot_count <= 6:
            return 300, 310
        return 220, 260


    def apply_style(self):
        self.setStyleSheet("""
            QWidget {
                background: #f4f7fb;
                color: #17212b;
                font-family: Segoe UI, Arial, sans-serif;
                font-size: 10pt;
            }
            QWidget#SettingsPanel {
                background: #ffffff;
                border: 1px solid #dce3eb;
                border-radius: 8px;
            }
            QGroupBox {
                background: #ffffff;
                border: 1px solid #dce3eb;
                border-radius: 8px;
                margin-top: 18px;
                padding: 12px 10px 10px 10px;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 4px;
                color: #425466;
            }
            QLabel {
                background: transparent;
            }
            QCheckBox {
                background: transparent;
                spacing: 6px;
            }
            QSpinBox, QDoubleSpinBox {
                background: #ffffff;
                border: 1px solid #cfd8e3;
                border-radius: 6px;
                padding: 3px 6px;
                min-height: 24px;
            }
            QLineEdit {
                background: #ffffff;
                border: 1px solid #cfd8e3;
                border-radius: 6px;
                padding: 3px 6px;
                min-height: 24px;
            }
            QScrollArea {
                border: 0;
                background: transparent;
            }
        """)


    def show_window(self):
        layout = QGridLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(12)

        self.current_size = 0
        self.current_emg_timestamp = 0
        self.counter = 0

        self.create_app_settings()
        self.create_sound_settings()
        self.create_scale_settings()    # создать блок с настройками масштабирования    --> self.box_scale_settings
        self.create_filter_settings()   # создать блок с настройками фильтрации         --> self.box_filter_settings

        self.create_filters()
        self.create_emg_graphs()        # создать блок с графиками миограммы            --> self.plot_emg_graph

        self.settings_box = QWidget()
        self.settings_box.setObjectName("SettingsPanel")
        self.settings_layout = QVBoxLayout(self.settings_box)
        self.settings_layout.setContentsMargins(12, 12, 12, 12)
        self.settings_layout.setSpacing(10)
        self.populate_settings_panel()

        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setWidget(self.settings_box)
        settings_scroll.setMinimumWidth(430)

        self.plots_area = QWidget()
        self.plots_layout = QGridLayout(self.plots_area)
        self.plots_layout.setContentsMargins(0, 0, 0, 0)
        self.plots_layout.setHorizontalSpacing(10)
        self.plots_layout.setVerticalSpacing(10)
        self.populate_plots_layout()

        layout.addWidget(settings_scroll, 0, 0)
        layout.addWidget(self.plots_area, 0, 1)
        layout.setColumnStretch(0, 0)
        layout.setColumnStretch(1, 1)
        
        self.show()


    def populate_settings_panel(self):
        self.clear_layout(self.settings_layout)
        self.settings_layout.addWidget(self.box_app_settings)
        self.settings_layout.addWidget(self.box_sound_settings)
        self.settings_layout.addWidget(self.box_scale_settings)
        self.settings_layout.addWidget(self.box_filter_settings)
        self.settings_layout.addStretch(1)


    def create_app_settings(self):
        self.box_app_settings = QGroupBox("Settings")
        layout = QGridLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(6)

        label_lsl_stream = QLabel("LSL stream", self)
        self.edit_lsl_stream_name = QLineEdit(self.params["LSL_stream_name"], self)
        self.edit_lsl_stream_name.textChanged[str].connect(self.set_lsl_stream_name)
        self.edit_lsl_stream_name.editingFinished.connect(self.finish_lsl_stream_name_edit)

        label_fs = QLabel("Sampling", self)
        self.spin_box_fs = self.spin_box(1, 100000, self.params["Fs"])
        self.spin_box_fs.setSuffix(" Hz")
        self.spin_box_fs.valueChanged[int].connect(self.set_sampling_frequency)

        button_save = QPushButton("Save", self)
        button_save.clicked.connect(self.save_settings_clicked)
        button_save_as = QPushButton("Save As...", self)
        button_save_as.clicked.connect(self.save_settings_as_clicked)
        button_load = QPushButton("Load...", self)
        button_load.clicked.connect(self.load_settings_clicked)

        layout.addWidget(label_lsl_stream, 0, 0)
        layout.addWidget(self.edit_lsl_stream_name, 0, 1, 1, 2)
        layout.addWidget(label_fs, 1, 0)
        layout.addWidget(self.spin_box_fs, 1, 1, 1, 2)
        layout.addWidget(button_save, 2, 0)
        layout.addWidget(button_save_as, 2, 1)
        layout.addWidget(button_load, 2, 2)
        self.box_app_settings.setLayout(layout)


    def create_sound_settings(self):
        self.box_sound_settings = QGroupBox("Sound")
        layout = QGridLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(6)

        label_sound = QLabel("File", self)
        self.edit_sound_path = QLineEdit(self.sound_path, self)
        self.edit_sound_path.editingFinished.connect(self.finish_sound_path_edit)

        button_load_sound = QPushButton("Load...", self)
        button_load_sound.clicked.connect(self.choose_sound_file)

        self.button_sound_play = QPushButton("Start", self)
        self.button_sound_play.clicked.connect(self.play_sound)
        self.button_sound_pause = QPushButton("Pause", self)
        self.button_sound_pause.clicked.connect(self.pause_sound)
        self.button_sound_stop = QPushButton("Stop", self)
        self.button_sound_stop.clicked.connect(self.stop_sound)

        self.label_sound_status = QLabel("", self)

        layout.addWidget(label_sound, 0, 0)
        layout.addWidget(self.edit_sound_path, 0, 1, 1, 2)
        layout.addWidget(button_load_sound, 0, 3)
        layout.addWidget(self.button_sound_play, 1, 0)
        layout.addWidget(self.button_sound_pause, 1, 1)
        layout.addWidget(self.button_sound_stop, 1, 2)
        layout.addWidget(self.label_sound_status, 2, 0, 1, 4)
        self.box_sound_settings.setLayout(layout)
        self.load_sound_file(save=False)


    def resolve_sound_path(self, path=None):
        path = (path or self.sound_path or "sound.mp3").strip()
        if os.path.isabs(path):
            return os.path.abspath(path)

        settings_dir = os.path.dirname(self.settings_path)
        candidates = [
            os.path.abspath(os.path.join(settings_dir, path)),
            os.path.abspath(path),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        return candidates[0]


    def load_sound_file(self, save=True):
        if hasattr(self, "edit_sound_path"):
            self.sound_path = self.edit_sound_path.text().strip() or "sound.mp3"
            if self.edit_sound_path.text() != self.sound_path:
                self.edit_sound_path.setText(self.sound_path)
        self.params["sound_path"] = self.sound_path

        self.audio_player.stop()
        resolved_path = self.resolve_sound_path()
        if os.path.isfile(resolved_path):
            self.audio_player.setMedia(QMediaContent(QUrl.fromLocalFile(resolved_path)))
            if hasattr(self, "label_sound_status"):
                self.label_sound_status.setText(f"Loaded: {os.path.basename(resolved_path)}")
        else:
            self.audio_player.setMedia(QMediaContent())
            if hasattr(self, "label_sound_status"):
                self.label_sound_status.setText(f"File not found: {resolved_path}")
        self.update_audio_buttons()
        if save:
            self.schedule_save_settings()


    def finish_sound_path_edit(self):
        self.load_sound_file()


    def choose_sound_file(self):
        start_path = self.resolve_sound_path()
        start_dir = os.path.dirname(start_path) if os.path.isdir(os.path.dirname(start_path)) else os.getcwd()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load sound",
            start_dir,
            "Audio files (*.mp3 *.wav *.ogg *.flac *.m4a);;All files (*)",
        )
        if not path:
            return
        self.sound_path = os.path.abspath(path)
        self.edit_sound_path.setText(self.sound_path)
        self.load_sound_file()


    def has_sound_file(self):
        return os.path.isfile(self.resolve_sound_path())


    def play_sound(self):
        if hasattr(self, "edit_sound_path") and self.edit_sound_path.text().strip() != self.sound_path:
            self.load_sound_file()
        if not self.has_sound_file():
            QMessageBox.warning(self, "Sound", f"Sound file was not found:\n{self.resolve_sound_path()}")
            self.update_audio_buttons()
            return
        self.audio_player.play()


    def pause_sound(self):
        self.audio_player.pause()


    def stop_sound(self):
        self.audio_player.stop()


    def update_audio_buttons(self, state=None):
        if not all(hasattr(self, name) for name in ("button_sound_play", "button_sound_pause", "button_sound_stop")):
            return
        state = self.audio_player.state() if state is None else state
        has_file = self.has_sound_file()
        is_playing = state == QMediaPlayer.PlayingState
        is_paused = state == QMediaPlayer.PausedState
        self.button_sound_play.setEnabled(has_file and not is_playing)
        self.button_sound_pause.setEnabled(has_file and is_playing)
        self.button_sound_stop.setEnabled(has_file and (is_playing or is_paused))


    def populate_plots_layout(self):
        self.clear_layout(self.plots_layout)
        rows, columns = self.get_plot_grid()
        for column in range(10):
            self.plots_layout.setColumnStretch(column, 0)
        for row in range(2):
            self.plots_layout.setRowStretch(row, 0)
        for i, plot in enumerate(self.plots):
            row = 0 if self.plot_count <= 3 else i // columns
            column = i if self.plot_count <= 3 else i % columns
            self.plots_layout.addWidget(plot, row, column)
        for column in range(columns):
            self.plots_layout.setColumnStretch(column, 1)
        for row in range(rows):
            self.plots_layout.setRowStretch(row, 1)


    def rebuild_plots(self, reset_buffers=True):
        if reset_buffers:
            self.reset_plot_buffers(fill_zeros=True)
            self.timestamp = 0
        self.create_filters()
        self.create_emg_graphs()
        self.populate_plots_layout()

    def create_emg_graphs(self):
        # EMG/TKEO(EMG) vs time plot
        titles = [plot_config["title"] for plot_config in self.plot_settings]
        if self.check_box_show_tkeo_emg.isChecked():        # если показывать TKEO
            titles = [t + ': TKEO' for t in titles] 
        pen = pg.mkPen(color=(255, 255, 255), width=1.4)               # set white color for a curve 
        min_width, min_height = self.get_plot_minimum_size()

        self.plots = [pg.PlotWidget() for _ in range(self.plot_count)]     # list с виджетами для графиков миограмм
        self.lines = []                                     # list для сохранения кривых
        for i, plot in enumerate(self.plots):
            plot_config = self.plot_settings[i]
            scale_factor = 10 ** plot_config["scale_factor"]

            plot.setMinimumSize(min_width, min_height)
            plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            plot.setBackground("#111820")  # set black color for a background

            line = plot.plot(y=self.emg[i], x=self.ts, pen=pen)    # отображение "ничего" на месте сигнала миограммы
            self.lines.append(line)
             
            plot.setTitle(titles[i], color="#edf2f7", size="11pt")
            # self.plot_graph.setLabel("left", "Voltage (mV)")
            plot.setLabel("bottom", "Time (ms)", color="#cbd5e1")
            plot.setLabel("left", "mV", color="#cbd5e1")
            plot.showGrid(x=True, y=True, alpha=0.22)
            plot.getAxis("bottom").setPen(pg.mkPen("#7b8794"))
            plot.getAxis("left").setPen(pg.mkPen("#7b8794"))
            plot.getAxis("bottom").setTextPen(pg.mkPen("#cbd5e1"))
            plot.getAxis("left").setTextPen(pg.mkPen("#cbd5e1"))
            plot.setYRange(plot_config["min_value"] * scale_factor, plot_config["max_value"] * scale_factor)

    def create_filters(self):
        n_ch = self.plot_count
        fs = self.params["Fs"]
        nyquist = fs / 2
        # 50 Hz Notch filter
        
        self.sos_notch = None
        self.zi_notch = None
        if 0 < self.notch_fr < nyquist and self.notch_width > 0:
            Q = self.notch_fr / self.notch_width
            b_notch, a_notch = iirnotch(self.notch_fr, Q, fs=fs)
            self.sos_notch = tf2sos(b_notch, a_notch)
            zi_base = sosfilt_zi(self.sos_notch)
            self.zi_notch = tile(zi_base[:, :, newaxis], (1, 1, n_ch))
            
        # butterworth filter
        
        lower_fr, upper_fr = None, None
        butter_type = None
        if self.check_box_lower_fr.isChecked() and 0 < self.butter_lower_fr < nyquist:
            lower_fr = self.butter_lower_fr
        if self.check_box_upper_fr.isChecked() and 0 < self.butter_upper_fr < nyquist:
            upper_fr = self.butter_upper_fr
        if lower_fr is not None and upper_fr is not None and lower_fr < upper_fr:
            butter_type='bandpass'
            freqs = [lower_fr, upper_fr]
        elif lower_fr is None and upper_fr is not None:
            butter_type='lowpass'
            freqs=upper_fr
        elif lower_fr is not None and upper_fr is None:
            butter_type='highpass'
            freqs=lower_fr
        self.sos_butter = None
        self.zi_butter = None
        if butter_type is not None:
            self.sos_butter = butter(N=self.butter_order, Wn=freqs, btype=butter_type, output='sos', fs=fs)
            zi_base = sosfilt_zi(self.sos_butter)
            self.zi_butter = tile(zi_base[:, :, newaxis], (1, 1, n_ch))
    
    def get_data_nvx(self, msg, ts):     # get data from nvx or speed
        emg = msg
        if self.params["stream_mode"] == "NVX":
            raw_emg_ch = [plot_config["channels"] for plot_config in self.plot_settings]        # emg_channels : list of channel pairs
            
            emg_ch = raw_emg_ch # pairs of electrodes, eg [[64, 65], [66, 67]]

            emg = array([diff(msg[:, ch], axis=1).squeeze() * 1000 for ch in emg_ch]).T.round(3)   # взять только каналы с ЭМГ и посчитать их разницу --> np.array [n_samples, n_emg_ch]
        
        self.process_data(emg)  # вызвать функцию для обработки данных
    
    def get_data_lsl(self, sample):
        # sample: list of samples, size = n_channels
        raw_emg_ch = [plot_config["channels"] for plot_config in self.plot_settings]            # EMG channel pairs
        #print(raw_emg_ch)
        #emg_ch = [[ch, ch+1] for ch in raw_emg_ch[::2]]     # pairs of electrodes (one or two), eg [[64, 65], [66, 67]]
        emg_ch = raw_emg_ch
        sample = array(sample)
        self.data.append([diff(sample[ch1_ch2]).squeeze() * 1000 for ch1_ch2 in emg_ch])
        # self.data.append([diff(array(sample)[ch1_ch2]).squeeze() *1000 for ch1_ch2 in emg_ch])
        if len(self.data) >= self.params["LSL_block_size"]:     # если набралось нужное количество сэмплов
            # print(f"update plots (new epoch): {time.perf_counter() - self.t1:.6f} сек")
            # self.t1 = time.perf_counter()
            self.process_data(array(self.data).round(3))        # вызвать функцию для обработки данных
            self.data = []                                      # очистить стек с данными

    def TKEO(self, x):
        if x.shape[0] < 3:
            return x
        tkeo = x[1:-1]**2 - x[:-2] * x[2:]
        return vstack([tkeo[0], tkeo, tkeo[-1]])   # добавление крайних соседей для сохранения длины
            
    def process_data(self, emg):
        # emg --> np.array [n_samples, n_emg_ch]
        emg = array(emg)
        if emg.ndim == 1:
            emg = emg.reshape(-1, 1)

        # filtering                                        -- optional (for NVX or NeoRec data)
        if self.check_box_notch.isChecked() and self.sos_notch is not None:                  # 50 Hz Notch filter
            emg, self.zi_notch = sosfilt(self.sos_notch, emg, axis=0, zi=self.zi_notch)
        
        if self.check_box_butter.isChecked() and self.sos_butter is not None:                 # bandpass (/highpass/lowpass) butterworth filter
            emg, self.zi_butter = sosfilt(self.sos_butter, emg, axis=0, zi=self.zi_butter)

        if self.check_box_show_tkeo_emg.isChecked():          # calculate TKEO
            emg = self.TKEO(emg)

        # update data
        time = int(emg.shape[0] * 1000 / self.params["Fs"])
        self.ts.extend(arange(self.timestamp, self.timestamp + time, self.ts_step_ms))
        
        self.timestamp += time
        for i in range(min(emg.shape[1], len(self.lines))):
            self.emg[i].extend(emg[:, i])
            self.lines[i].setData(y=self.emg[i], x=self.ts)
            

    def create_scale_settings(self):
        self.box_scale_settings = QGroupBox("Plots")
        self.scale_settings_layout = QGridLayout()
        self.scale_settings_layout.setHorizontalSpacing(8)
        self.scale_settings_layout.setVerticalSpacing(6)
        self.box_scale_settings.setLayout(self.scale_settings_layout)
        self.populate_plot_settings_controls()


    def populate_plot_settings_controls(self):
        self.clear_layout(self.scale_settings_layout)

        label_count = QLabel("Graphs", self)
        count_box = self.spin_box(1, 10, self.plot_count)
        count_box.valueChanged[int].connect(self.set_plot_count)
        self.scale_settings_layout.addWidget(label_count, 0, 0)
        self.scale_settings_layout.addWidget(count_box, 0, 1)

        headers = ["#", "Name", "Ch 1", "Ch 2", "1E", "Min", "Max"]
        for column, header in enumerate(headers):
            self.scale_settings_layout.addWidget(QLabel(header, self), 1, column)

        for row, plot_config in enumerate(self.plot_settings, start=2):
            index = row - 2
            channels = plot_config["channels"]

            index_label = QLabel(f"{index + 1}.", self)
            title_edit = QLineEdit(plot_config["title"], self)
            ch1_box = self.spin_box(0, 512, channels[0])
            ch2_box = self.spin_box(0, 512, channels[1])
            scale_box = self.spin_box(-20, 20, plot_config["scale_factor"])
            min_box = self.spin_box(-100, 100, plot_config["min_value"])
            max_box = self.spin_box(-100, 100, plot_config["max_value"])

            title_edit.textChanged[str].connect(lambda value, plot_index=index: self.set_plot_title(plot_index, value))
            ch1_box.valueChanged[int].connect(lambda value, plot_index=index: self.set_plot_channel(plot_index, 0, value))
            ch2_box.valueChanged[int].connect(lambda value, plot_index=index: self.set_plot_channel(plot_index, 1, value))
            scale_box.valueChanged[int].connect(lambda value, plot_index=index: self.set_plot_scale_factor(plot_index, value))
            min_box.valueChanged[int].connect(lambda value, plot_index=index: self.set_plot_min_value(plot_index, value))
            max_box.valueChanged[int].connect(lambda value, plot_index=index: self.set_plot_max_value(plot_index, value))

            self.scale_settings_layout.addWidget(index_label, row, 0)
            self.scale_settings_layout.addWidget(title_edit, row, 1)
            self.scale_settings_layout.addWidget(ch1_box, row, 2)
            self.scale_settings_layout.addWidget(ch2_box, row, 3)
            self.scale_settings_layout.addWidget(scale_box, row, 4)
            self.scale_settings_layout.addWidget(min_box, row, 5)
            self.scale_settings_layout.addWidget(max_box, row, 6)


    def create_filter_settings(self):
        self.box_filter_settings = QGroupBox("Filters")
        # self.box_filter_settings.setStyleSheet("QWidget""{""background : white;""}")
        layout = QGridLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(4)

        # show tkeo and filtered emg
        self.check_box_show_emg = self.check_box(self.show_raw_emg, 'Raw')
        self.check_box_show_emg.clicked.connect(self.schedule_save_settings)
        self.check_box_show_tkeo_emg = self.check_box(self.show_tkeo_emg, 'TKEO')
        self.check_box_show_tkeo_emg.clicked.connect(self.update_plot_title)
        self.check_box_show_tkeo_emg.clicked.connect(self.schedule_save_settings)

        # 5-150 Hz Butterworth bandpass filter 
        label_order = QLabel('Ord', self)
        spin_box_order = self.spin_box(0, 20, self.butter_order)
        spin_box_order.valueChanged[int].connect(self.set_butter_order)
        self.check_box_butter = self.check_box(self.use_butter, 'Butter')
        self.check_box_butter.clicked.connect(self.on_filter_settings_changed)
        box_lower_fr = self.spin_box(0, 500, self.butter_lower_fr)
        box_lower_fr.setSuffix(' Hz')
        box_lower_fr.valueChanged[int].connect(self.set_butter_lower_fr)
        self.check_box_lower_fr = self.check_box(self.use_butter_lower, 'Low')
        self.check_box_lower_fr.clicked.connect(self.on_filter_settings_changed)
        box_upper_fr = self.spin_box(0, 500, self.butter_upper_fr)
        box_upper_fr.setSuffix(' Hz')
        box_upper_fr.valueChanged[int].connect(self.set_butter_upper_fr)
        self.check_box_upper_fr = self.check_box(self.use_butter_upper, 'High')
        self.check_box_upper_fr.clicked.connect(self.on_filter_settings_changed)

        # 50 Hz Notch filter
        label_notch_fr = QLabel('Freq', self)
        box_notch_fr = self.spin_box(0, 500, self.notch_fr)
        box_notch_fr.setSuffix(' Hz')
        box_notch_fr.valueChanged[int].connect(self.set_notch_fr)
        self.check_box_notch = self.check_box(self.use_notch, 'Notch')
        self.check_box_notch.clicked.connect(self.on_filter_settings_changed)
        label_notch_width = QLabel('Width', self)
        box_notch_width = self.spin_box(1, 500, self.notch_width)
        box_notch_width.setSuffix(' Hz')
        box_notch_width.valueChanged[int].connect(self.set_notch_width)

        layout.addWidget(self.check_box_show_emg, 0, 0)
        layout.addWidget(self.check_box_show_tkeo_emg, 0, 1)
        layout.addWidget(self.check_box_butter, 1, 0)
        layout.addWidget(label_order, 1, 1)
        layout.addWidget(spin_box_order, 1, 2)
        layout.addWidget(self.check_box_lower_fr, 2, 0)
        layout.addWidget(box_lower_fr, 2, 1, 1, 2)
        layout.addWidget(self.check_box_upper_fr, 3, 0)
        layout.addWidget(box_upper_fr, 3, 1, 1, 2)
        layout.addWidget(self.check_box_notch, 4, 0)
        layout.addWidget(label_notch_fr, 4, 1)
        layout.addWidget(box_notch_fr, 4, 2)
        layout.addWidget(label_notch_width, 5, 1)
        layout.addWidget(box_notch_width, 5, 2)
        
        self.box_filter_settings.setLayout(layout)


    def spin_box(self, min, max, value, data_type = 'int', step=1, decimals=4):
        if data_type == 'int':
            spin_box = QSpinBox(self)
        else:
            spin_box = QDoubleSpinBox(self)
            spin_box.setDecimals(decimals)
        spin_box.setRange(min, max)
        spin_box.setValue(value)
        spin_box.setSingleStep(step)
        return spin_box
    

    def spin_box_with_unit(self, unit, min, max, value, function=None):
        box = QWidget()
        layout = QGridLayout()
        spin_box = self.spin_box(min, max, value)
        if function is not None:
            spin_box.valueChanged[int].connect(function)
        label_time = QLabel(unit, self)
        layout.addWidget(spin_box, 0, 0, 1, 2)
        layout.addWidget(label_time, 0, 2, 1, 1)
        box.setLayout(layout)

        return box


    def check_box(self, state, text=''):
        check_box = QCheckBox(text, self)
        if state:
            check_box.toggle()
        return check_box



    def set_plot_count(self, value):
        if value == self.plot_count:
            return
        self.resize_plot_settings(value)
        self.populate_plot_settings_controls()
        self.rebuild_plots(reset_buffers=True)
        if hasattr(self, "data"):
            self.data = []
        self.schedule_save_settings()


    def set_plot_channel(self, index, channel_index, value):
        self.plot_settings[index]["channels"][channel_index] = value
        self.sync_plot_params()
        if hasattr(self, "data"):
            self.data = []
        if index < len(self.emg):
            maxlen = self.emg[index].maxlen
            self.emg[index] = deque([0 for _ in range(maxlen)], maxlen=maxlen)
            if index < len(self.lines):
                self.lines[index].setData(y=self.emg[index], x=self.ts)
        self.schedule_save_settings()


    def set_plot_title(self, index, value):
        self.plot_settings[index]["title"] = value.strip() or self.params.get("default_plot_title", "APB")
        self.sync_plot_params()
        self.update_plot_title()
        self.schedule_save_settings()


    def apply_plot_y_range(self, index):
        plot_config = self.plot_settings[index]
        scale_factor = 10 ** plot_config["scale_factor"]
        self.plots[index].setYRange(plot_config["min_value"] * scale_factor, plot_config["max_value"] * scale_factor)


    def set_plot_scale_factor(self, index, value):
        self.plot_settings[index]["scale_factor"] = value
        self.sync_plot_params()
        self.apply_plot_y_range(index)
        self.schedule_save_settings()


    def set_plot_min_value(self, index, value):
        self.plot_settings[index]["min_value"] = value
        self.sync_plot_params()
        self.apply_plot_y_range(index)
        self.schedule_save_settings()


    def set_plot_max_value(self, index, value):
        self.plot_settings[index]["max_value"] = value
        self.sync_plot_params()
        self.apply_plot_y_range(index)
        self.schedule_save_settings()


    def set_sampling_frequency(self, value):
        value = int(value)
        if value == self.params["Fs"]:
            return
        self.params["Fs"] = value
        self.reset_runtime_buffers(fill_zeros=True)
        self.timestamp = 0
        if hasattr(self, "data"):
            self.data = []
        self.rebuild_plots(reset_buffers=False)
        self.schedule_save_settings()


    def set_lsl_stream_name(self, value):
        value = value.strip()
        if not value or value == self.params["LSL_stream_name"]:
            return
        self.params["LSL_stream_name"] = value
        self.schedule_save_settings()


    def finish_lsl_stream_name_edit(self):
        value = self.edit_lsl_stream_name.text().strip()
        if not value:
            self.edit_lsl_stream_name.setText(self.params["LSL_stream_name"])
            return
        if value != self.edit_lsl_stream_name.text():
            self.edit_lsl_stream_name.setText(value)
        self.restart_lsl_receiver()


    def set_max_value(self, value):
        self.max_value = value
        scale_factor = 10 ** self.scale_factor
        for plot in self.plots:
            plot.setYRange(self.min_value * scale_factor, value * scale_factor)
        self.schedule_save_settings()


    def set_min_value(self, value):
        self.min_value = value
        scale_factor = 10 ** self.scale_factor
        for plot in self.plots:
            plot.setYRange(value * scale_factor, self.max_value * scale_factor)
        self.schedule_save_settings()


    def set_time_range_emg(self, value):
        self.time_range_emg = value * 1000 
        maxlen = int(value * 1000 / self.params["Fs"])
        self.ts =  deque(maxlen=maxlen)                             # стек с данными таймстемпов
        self.emg = [deque(maxlen=maxlen) for _ in range(self.plot_count)]     # стеки с данными EMG
        self.schedule_save_settings()


    def set_time_range_clf(self, value):
        self.time_range_clf = value * 1000 
        self.schedule_save_settings()
    
    
    def set_scale_factor(self, value):
        self.scale_factor = value
        scale_factor = 10 ** value
        for plot in self.plots:
            plot.setYRange(self.min_value*scale_factor, self.max_value*scale_factor)
        self.schedule_save_settings()
    

    def set_scale_offset(self, value):
        scale_factor = 10 ** self.scale_factor
        self.scale_offset = scale_factor * value
        self.schedule_save_settings()


    def set_notch_fr(self, value):
        self.notch_fr = value
        self.on_filter_settings_changed()
    

    def set_notch_width(self, value):
        self.notch_width = value
        self.on_filter_settings_changed()

    
    def set_butter_order(self, value):
        self.butter_order = value
        self.on_filter_settings_changed()

    
    def set_butter_lower_fr(self, value):
        self.butter_lower_fr = value
        self.on_filter_settings_changed()

    
    def set_butter_upper_fr(self, value):
        self.butter_upper_fr = value
        self.on_filter_settings_changed()


    def on_filter_settings_changed(self):
        self.create_filters()
        self.schedule_save_settings()


    def closeEvent(self, event):
        self.auto_save_timer.stop()
        self.audio_player.stop()
        self.save_last_settings()
        self.stop_lsl_receiver()
        super().closeEvent(event)

    
    def update_plot_title(self):
        titles = [plot_config["title"] for plot_config in self.plot_settings]
        if self.check_box_show_tkeo_emg.isChecked():        # если показывать TKEO
            titles = [t + ': TKEO' for t in titles] 
        for i, plot in enumerate(self.plots):
            plot.setTitle(titles[i], color="#edf2f7", size="11pt")
    
