"""
main.py - Windows desktop entry point for Crypto Forecast, built with cx_Freeze.
"""

import os
import site
import sys

# A windowed (no console) exe has no stdout/stderr, and writing to None crashes.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
if getattr(sys, "frozen", False):
    os.environ["KIVY_NO_CONSOLELOG"] = "1"
    # numba cannot write its compile cache from inside a frozen exe.
    os.environ["FAST_HDBSCAN_NUMBA_CACHE"] = "false"
os.environ["KIVY_NO_ARGS"] = "1"

# A frozen exe can leave site.USER_BASE as None, which crashes kivy_deps on import.
if getattr(site, "USER_BASE", None) is None:
    site.USER_BASE = os.path.dirname(sys.executable)

# Phone-shaped window. Must be set before kivy.core.window is imported.
from kivy.config import Config

Config.set("graphics", "width", "430")
Config.set("graphics", "height", "720")     # fits a 768-pixel-high laptop screen
Config.set("graphics", "resizable", "1")
Config.set("input", "mouse", "mouse,multitouch_on_demand")   # no red dots on right click

# Our own icon instead of the Kivy logo. It sits beside the exe when frozen,
# and beside main.py when run from source.
APP_DIR = os.path.dirname(os.path.abspath(
    sys.executable if getattr(sys, "frozen", False) else __file__))
ICON_PATH = next((p for p in (os.path.join(APP_DIR, n) for n in ("icon.png", "icon.ico"))
                  if os.path.exists(p)), "")
if ICON_PATH:
    Config.set("kivy", "window_icon", ICON_PATH)    # before the window is created

# Give the app its own taskbar identity, so Windows does not group it under
# python.exe or reuse an icon cached for it. Must run before the window exists.
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Erald12.CryptoForecast")
    except Exception:
        pass                              # cosmetic only

import datetime
import json
import threading
import traceback

from kivy.app import App
from kivy.clock import Clock
from kivy.core.clipboard import Clipboard
from kivy.core.window import Window
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.modalview import ModalView
from kivy.uix.screenmanager import Screen, ScreenManager, SlideTransition
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput
from kivy.uix.togglebutton import ToggleButton

# Import failures happen before any handler exists, so they are caught here and
# shown on screen by ImportErrorApp instead of closing the app silently.
_IMPORT_ERROR = None
try:
    from app import config, progress
    from app.data import storage
    from app.data.fetcher import (
        InputError,
        default_start,
        load_history,
        parse_range,
        parse_symbols,
        set_cache_dir,
    )
    from app.forecasting.forecaster import HDBSCAN_OUTPUTS, MODEL_NAMES, OTHER_MODELS, Forecaster
    from app.forecasting.features import FEATURES
    from app.config import DEFAULT_TIMEFRAME, TIMEFRAMES
    from app.forecasting.model_store import list_models, load_model, save_model
    from app.ui.screens.asset_detail_screen import AssetDetailScreen
    from app.ui.screens.dashboard_screen import DashboardScreen
    from app.ui.screens.chart_screen import ChartScreen
except Exception:
    _IMPORT_ERROR = traceback.format_exc()


# ---------------------------------------------------------------------------
# Error logging
# ---------------------------------------------------------------------------

LOG_FILENAME = "error.log"
LOG_MAX_BYTES = 512 * 1024
_log_lock = threading.Lock()
_log_dir = None

# Space above and below the content, in dp.
MARGIN_DP = 12


def set_log_dir(path):
    """Set the folder that holds error.log (the app's user_data_dir)."""
    global _log_dir
    try:
        os.makedirs(path, exist_ok=True)
        _log_dir = path
    except Exception:
        sys.stderr.write(traceback.format_exc())


def log_error(context, tb_text):
    """Append a full traceback to error.log. Never raises."""
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    entry = f"\n===== {stamp} | {context} =====\n{tb_text}\n"
    try:
        target_dir = (_log_dir or os.environ.get("ANDROID_PRIVATE")
                      or os.path.expanduser("~"))
        path = os.path.join(target_dir, LOG_FILENAME)
        with _log_lock:
            if os.path.exists(path) and os.path.getsize(path) > LOG_MAX_BYTES:
                os.replace(path, path + ".1")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(entry)
    except Exception:
        # Logging must never take the app down; fall back to stderr.
        sys.stderr.write(entry)
        sys.stderr.write(traceback.format_exc())


def _install_global_excepthook():
    """Catch exceptions that escape every explicit handler."""
    def hook(exc_type, exc_value, exc_tb):
        try:
            text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            log_error("uncaught", text)
        except Exception:
            sys.stderr.write(traceback.format_exc())
    sys.excepthook = hook


# ---------------------------------------------------------------------------
# Window and taskbar icon (Windows)
# ---------------------------------------------------------------------------

def set_windows_icon(*_):
    """Hand icon.ico to Windows for the title bar (small) and taskbar (big)."""
    ico = os.path.join(APP_DIR, "icon.ico")
    if sys.platform != "win32" or not os.path.exists(ico):
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32")
        kernel32 = ctypes.WinDLL("kernel32")
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                      ctypes.c_int, ctypes.c_int, wintypes.UINT]
        user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                        wintypes.WPARAM, wintypes.LPARAM]
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.EnumThreadWindows.argtypes = [wintypes.DWORD, enum_proc, wintypes.LPARAM]

        # (ICON_SMALL, 32 px) and (ICON_BIG, 256 px); 1 = image is an icon, 0x10 = from file
        icons = [(which, user32.LoadImageW(None, ico, 1, size, size, 0x10))
                 for which, size in ((0, 32), (1, 256))]

        def apply(hwnd, _param):
            if user32.IsWindowVisible(hwnd):
                for which, handle in icons:
                    if handle:
                        user32.SendMessageW(hwnd, 0x0080, which, handle)    # WM_SETICON
            return True

        user32.EnumThreadWindows(kernel32.GetCurrentThreadId(), enum_proc(apply), 0)
    except Exception:
        log_error("window-icon", traceback.format_exc())


# ---------------------------------------------------------------------------
# Shared UI helpers
# ---------------------------------------------------------------------------

def _wrapped_label(text, **kwargs):
    """Label that wraps to its container width and grows to fit its text."""
    lbl = Label(text=text, halign="left", valign="top", size_hint_y=None, **kwargs)
    lbl.bind(width=lambda inst, w: setattr(inst, "text_size", (w, None)))
    lbl.bind(texture_size=lambda inst, ts: setattr(inst, "height", ts[1] + dp(4)))
    return lbl


def _copy_to_clipboard(text):
    try:
        Clipboard.copy(text)
    except Exception:
        log_error("clipboard", traceback.format_exc())


class ErrorPanel(BoxLayout):
    """Scrollable error view with Copy / Retry (and optional Close) actions."""

    def __init__(self, title, details, on_retry, on_dismiss=None, **kwargs):
        super().__init__(orientation="vertical", spacing=dp(10),
                         padding=dp(16), **kwargs)

        self.add_widget(_wrapped_label(title, font_size=sp(20), bold=True))
        self.add_widget(_wrapped_label(
            "Full traceback saved to error.log in the app storage folder.",
            font_size=sp(14), color=(0.75, 0.75, 0.75, 1)))

        scroll = ScrollView(do_scroll_x=False, bar_width=dp(6), size_hint=(1, 1))
        scroll.add_widget(_wrapped_label(details, font_size=sp(12)))
        self.add_widget(scroll)

        row = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(10))
        row.add_widget(Button(text="Copy", font_size=sp(16),
                              on_release=lambda *_: _copy_to_clipboard(details)))
        row.add_widget(Button(text="Retry", font_size=sp(16),
                              on_release=lambda *_: on_retry()))
        if on_dismiss is not None:
            row.add_widget(Button(text="Close", font_size=sp(16),
                                  on_release=lambda *_: on_dismiss()))
        self.add_widget(row)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class CryptoForecastApp(App):
    title = "Crypto Forecast"
    icon = ICON_PATH

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.screen_manager = None
        self.root_container = None
        self.forecaster = None
        self._hdbscan_output = "quantile"    # or "gaussian", chosen in Settings
        self._forecasts = {}
        self._histories = {}          # candles in memory, per symbol
        self._request = None          # validated: {"symbols": [...], "start": str|None, "end": str|None}
        self._busy = False
        self._retry_action = self._bootstrap

    # -- lifecycle ----------------------------------------------------------

    def build(self):
        self.screen_manager = ScreenManager(transition=SlideTransition(duration=0.22))
        self.root_container = BoxLayout(orientation="vertical",
                                        padding=[dp(12), dp(MARGIN_DP),
                                                 dp(12), dp(MARGIN_DP)])
        self.root_container.add_widget(self.screen_manager)
        try:
            set_log_dir(self.user_data_dir)
            set_cache_dir(os.path.join(self.user_data_dir, "market_cache"))
            Window.clearcolor = config.BG_COLOR
            Window.minimum_width, Window.minimum_height = 380, 560
            Window.softinput_mode = "below_target"
            Window.bind(on_keyboard=self._on_keyboard)
            progress.set_listener(self._on_progress)
            self._bootstrap()
        except Exception:
            self._show_fatal("startup", traceback.format_exc())
        return self.root_container

    def on_start(self):
        Clock.schedule_once(set_windows_icon, 0)    # once the window is on screen

    # -- setup --------------------------------------------------------------

    def _bootstrap(self, *_):
        """Create screens (once). Nothing runs until the user asks."""
        self._retry_action = self._bootstrap
        self._remove_screen("error")

        if not self.screen_manager.has_screen("dashboard"):
            if self.forecaster is None:
                self.forecaster = Forecaster(self._saved_model())
                prefs = self._load_prefs()
                output = prefs.get("hdbscan_output") or prefs.get("model")
                if output in ("quantile", "gaussian"):
                    self._hdbscan_output = output
                saved = prefs.get("settings")
                if saved:
                    self.forecaster.cfg = saved
            symbols = self._saved_symbols()
            dashboard = DashboardScreen(
                name="dashboard",
                assets=symbols,
                on_refresh=self.refresh_forecasts,
                on_apply=self.apply_request,
                on_asset_selected=self.open_asset,
                on_expand=self.open_chart,
                on_action=self.run_action,
                on_switch_model=self.switch_model,
                on_stop=self.stop_job,
                model_name=self._model_button_name(),
                default_request={
                    "tickers": " ".join(symbols),
                    "start": default_start().strftime("%Y-%m"),
                    "end": "",
                },
            )
            self.screen_manager.add_widget(dashboard)
            detail = AssetDetailScreen(name="detail", on_back=self.go_dashboard,
                                       on_expand=self.open_chart)
            self.screen_manager.add_widget(detail)
            chart = ChartScreen(name="chart", on_back=self.go_back_from_chart)
            self.screen_manager.add_widget(chart)

        self.screen_manager.current = "dashboard"

    # -- navigation ---------------------------------------------------------

    @property
    def dashboard(self):
        return self.screen_manager.get_screen("dashboard")

    def open_asset(self, symbol):
        try:
            detail = self.screen_manager.get_screen("detail")
            detail.show_asset(symbol, self._forecasts.get(symbol))
            self.screen_manager.transition.direction = "left"
            self.screen_manager.current = "detail"
        except Exception:
            self._report_error(f"open_asset:{symbol}", "Could not open asset")

    def open_chart(self, symbol):
        try:
            current = self.screen_manager.current
            if current != "chart":
                self._chart_return = current
            chart = self.screen_manager.get_screen("chart")
            chart.show_forecast(symbol, self._forecasts.get(symbol))
            self.screen_manager.transition.direction = "left"
            self.screen_manager.current = "chart"
        except Exception:
            self._report_error(f"open_chart:{symbol}", "Could not open chart")

    def go_back_from_chart(self, *_):
        try:
            self.screen_manager.transition.direction = "right"
            self.screen_manager.current = getattr(self, "_chart_return", None) or "dashboard"
        except Exception:
            self._report_error("back-from-chart", "Navigation error")

    def go_dashboard(self, *_):
        try:
            self.screen_manager.transition.direction = "right"
            self.screen_manager.current = "dashboard"
        except Exception:
            self._report_error("go_dashboard", "Navigation error")

    def _on_keyboard(self, window, key, *args):
        # 27 = Esc. Go back one screen; on the dashboard it closes the app.
        if key == 27:
            try:
                current = self.screen_manager.current
                if current == "chart":
                    self.go_back_from_chart()
                    return True
                if current == "detail":
                    self.go_dashboard()
                    return True
            except Exception:
                self._report_error("back-key", "Navigation error")
        return False

    # -- refresh (background work) -----------------------------------------

    def apply_request(self, typed):
        """Check and remember the typed tickers and dates. Does not download or forecast."""
        try:
            if self._busy:
                return
            try:
                request = self._validate_request(typed)
            except InputError as exc:
                self.dashboard.show_input_error(exc)
                return
            self._request = request
            self._save_symbols(request["symbols"])
            self.dashboard.set_assets(request["symbols"])
            self.dashboard.show_message("Applied. Tap Forecast to run.")
        except Exception:
            self._report_error("apply-request", "Could not apply the settings")

    def refresh_forecasts(self, *args):
        """
        Load data and forecast. The dashboard passes the typed request
        ({"tickers", "start", "end"}). With no request (Retry) the
        last valid one is used, or the defaults on the first run.
        """
        self._retry_action = self.refresh_forecasts
        try:
            if self._busy:
                return
            typed = args[0] if args and isinstance(args[0], dict) else None
            try:
                self._request = self._validate_request(typed or self._request_or_default())
            except InputError as exc:
                self.dashboard.show_input_error(exc)
                return
            self._save_symbols(self._request["symbols"])

            progress.clear_stop()
            self._busy = True
            self._remove_screen("error")
            self.screen_manager.current = "dashboard"
            self.dashboard.set_assets(self._request["symbols"])
            self.dashboard.set_busy(True)
            threading.Thread(target=self._refresh_worker, args=(self._request,),
                             name="forecast-refresh", daemon=True).start()
        except Exception:
            self._busy = False
            self._report_error("refresh-start", "Could not start refresh")

    def _request_or_default(self):
        if self._request is not None:
            return {"tickers": " ".join(self._request["symbols"]),
                    "start": self._request["start"] or "",
                    "end": self._request["end"] or ""}
        return {"tickers": " ".join(self._saved_symbols()),
                "start": default_start().strftime("%Y-%m"),
                "end": ""}

    # -- remembered tickers -------------------------------------------------

    def _prefs_path(self):
        return os.path.join(self.user_data_dir, "prefs.json")

    def _load_prefs(self):
        try:
            with open(self._prefs_path(), encoding="utf-8") as fh:
                prefs = json.load(fh)
            return prefs if isinstance(prefs, dict) else {}
        except Exception:
            return {}                     # no file yet, or unreadable

    def _save_pref(self, key, value):
        """Change one setting and keep the others."""
        try:
            prefs = self._load_prefs()
            prefs[key] = value
            with open(self._prefs_path(), "w", encoding="utf-8") as fh:
                json.dump(prefs, fh)
        except Exception:
            log_error("save-prefs", traceback.format_exc())

    def _saved_model(self):
        model = self._load_prefs().get("model")
        return model if model in MODEL_NAMES else Forecaster().model

    def _model_button_name(self):
        kind = self.forecaster.model
        return "HDBSCAN" if kind in HDBSCAN_OUTPUTS else MODEL_NAMES[kind]

    def switch_model(self):
        """Cycle HDBSCAN -> kNN-DTW -> UCR-DTW -> Matrix Profile. Takes effect on the next run."""
        try:
            if self._busy:
                self.dashboard.show_message("Wait for the current run to finish, then tap Model again.")
                return
            order = [self._hdbscan_output, *OTHER_MODELS]
            current = self.forecaster.model
            index = 0 if current in HDBSCAN_OUTPUTS else order.index(current)
            self.forecaster.model = order[(index + 1) % len(order)]
            self._save_pref("model", self.forecaster.model)
            name = self._model_button_name()
            self.dashboard.set_model_name(name)
            self.dashboard.show_message(f"{name} selected. Tap Train to update forecasts.")
        except Exception:
            self._report_error("switch-model", "Could not switch model")

    def _saved_symbols(self):
        """The tickers used last time, so the app opens on the user's own coins."""
        try:
            saved = self._load_prefs().get("tickers") or []
            symbols = parse_symbols(" ".join(saved), limit=config.MAX_TICKERS)
            if symbols:
                return list(symbols)
        except Exception:
            pass                          # bad saved tickers: use the defaults
        return list(config.ASSETS)

    def _save_symbols(self, symbols):
        self._save_pref("tickers", list(symbols))

    @staticmethod
    def _validate_request(typed):
        """Turn the typed text into a checked request. Raises InputError with a readable message."""
        symbols = parse_symbols(typed.get("tickers", ""), limit=config.MAX_TICKERS)
        start = (typed.get("start") or "").strip()
        end = (typed.get("end") or "").strip()
        parse_range(start, end)           # validates both dates and their order
        return {"symbols": symbols, "start": start or None, "end": end or None}

    def _refresh_worker(self, request):
        """Runs off the UI thread. Downloads data and runs the models per ticker."""
        forecasts, failures = {}, {}
        try:
            for symbol in request["symbols"]:
                progress.check()
                progress.prefix = symbol
                try:
                    history = load_history(symbol, start=request["start"],
                                           end=request["end"])
                    self._histories[symbol] = history
                    forecasts[symbol] = self.forecaster.forecast(history, symbol)
                except Exception:
                    tb = traceback.format_exc()
                    log_error(f"refresh:{symbol}", tb)
                    failures[symbol] = tb
            Clock.schedule_once(
                lambda _dt: self._on_refresh_done(forecasts, failures), 0)
        except progress.Cancelled:
            # Keep finished tickers, and the previous forecast for the others.
            kept = {s: f for s, f in self._forecasts.items() if s in request["symbols"]}
            kept.update(forecasts)

            def stopped(_dt):
                self._on_refresh_done(kept, failures)
                self._show_stopped(list(forecasts))

            Clock.schedule_once(stopped, 0)
        except Exception:
            tb = traceback.format_exc()
            log_error("refresh-worker", tb)
            Clock.schedule_once(
                lambda _dt: self._on_refresh_done({}, {"worker": tb}), 0)

    def stop_job(self):
        """Ask the worker to stop. It does so at its next progress step."""
        if self._busy:
            progress.request_stop()
            self.dashboard.show_message("Stopping...")

    def _show_stopped(self, done):
        finished = f"Finished: {', '.join(done)}." if done else "Nothing new was finished."
        self.dashboard.show_message(f"Stopped. {finished}")

    def _on_progress(self, text):
        """Called from the worker thread; the label is updated on the UI thread."""
        def show(_dt):
            if self._busy and not progress.stop_requested():
                self.dashboard.show_message(text)
        Clock.schedule_once(show, 0)

    def _on_refresh_done(self, forecasts, failures):
        """Runs on the UI thread."""
        self._busy = False
        try:
            self._forecasts = dict(forecasts)
            self.dashboard.set_busy(False)
            self.dashboard.render(self._forecasts)
            if failures:
                details = "\n\n".join(f"[{key}]\n{tb}" for key, tb in failures.items())
                self._show_error_dialog(
                    f"{len(failures)} item(s) failed to refresh", details)
        except Exception:
            try:
                self.dashboard.set_busy(False)
            except Exception:
                log_error("set_busy(false)", traceback.format_exc())
            self._report_error("render", "Dashboard update failed")

    # -- train / save / load ------------------------------------------------

    def run_action(self, action, typed):
        """action: train, save_data, load_data, save_forecast or load_forecast."""
        self._retry_action = lambda: self.run_action(action, typed)
        try:
            if self._busy:
                return
            if action == "settings":
                self._show_settings()
                return
            if action in ("load_data", "load_forecast", "load_model"):
                self._show_list(action, typed)
                return
            try:
                self._request = self._validate_request(typed)
            except InputError as exc:
                self.dashboard.show_input_error(exc)
                return
            symbols = self._request["symbols"]
            self._save_symbols(symbols)
            if typed.get("file"):
                self._request["file"] = typed["file"]
            progress.clear_stop()
            self._busy = True
            self.dashboard.set_assets(symbols)
            self.dashboard.set_busy(True)
            self.dashboard.show_message(f"Working: {action.replace('_', ' ')}...")
            threading.Thread(target=self._action_worker,
                             args=(action, self._request), daemon=True).start()
        except Exception:
            self._busy = False
            self._report_error(f"action-start:{action}", "Could not start")

    def _action_worker(self, action, request):
        folder = os.path.join(self.user_data_dir, "saved")
        failures, done = {}, []
        forecasts = {s: f for s, f in self._forecasts.items() if s in request["symbols"]}
        stopped = False
        for symbol in request["symbols"]:
            progress.prefix = symbol
            try:
                progress.check()
                if action == "save_model":
                    if symbol not in self.forecaster.trained:
                        raise ValueError("No trained model yet. Tap Train first.")
                    save_model(self._model_folder(), self.forecaster.trained[symbol])
                elif action in ("use_model", "retrain_model"):
                    saved = load_model(self._model_folder(), request["file"])
                    history = self._histories.get(symbol)      # loaded or downloaded earlier
                    if history is None:
                        history = load_history(symbol, start=request["start"],
                                               end=request["end"])
                        self._histories[symbol] = history
                    forecasts[symbol] = self.forecaster.forecast_saved(
                        history, symbol, saved, retrain=action == "retrain_model")
                elif action == "train":
                    history = self._histories.get(symbol)
                    if history is None:
                        history = load_history(symbol, start=request["start"],
                                               end=request["end"])
                        self._histories[symbol] = history
                    forecasts[symbol] = self.forecaster.forecast(history, symbol)
                elif action == "fetch_data":
                    self._histories[symbol] = load_history(symbol, start=request["start"],
                                                           end=request["end"])
                    forecasts.pop(symbol, None)      # the old forecast was made from older data
                elif action == "save_data":
                    if symbol not in self._histories:
                        raise ValueError("No data in memory. Tap Refresh or Train first.")
                    storage.save_data(folder, symbol, self._histories[symbol])
                elif action == "use_data":
                    self._histories[symbol] = storage.load_data(folder, request["file"])
                    forecasts.pop(symbol, None)
                elif action == "save_forecast":
                    if symbol not in forecasts:
                        raise ValueError("No forecast yet. Tap Train first.")
                    storage.save_forecast(folder, symbol, forecasts[symbol])
                elif action == "use_forecast":
                    saved = storage.load_forecast(folder, request["file"])
                    history = self._updated_history(folder, symbol, saved)
                    self._histories[symbol] = history
                    forecasts[symbol] = storage.compare(saved, history)
                done.append(symbol)
            except progress.Cancelled:
                stopped = True
                break
            except Exception:
                tb = traceback.format_exc()
                log_error(f"{action}:{symbol}", tb)
                failures[symbol] = tb

        def finish(_dt):
            self._on_refresh_done(forecasts, failures)
            if stopped:
                self._show_stopped(done)
            elif done:
                self.dashboard.show_message(
                    f"Done: {action.replace('_', ' ')} ({', '.join(done)})")

        Clock.schedule_once(finish, 0)

    def _show_settings(self):
        cfg = self.forecaster.cfg
        modal = ModalView(size_hint=(0.94, 0.95))
        panel = BoxLayout(orientation="vertical", spacing=dp(4), padding=dp(12),
                          size_hint_y=None)
        panel.bind(minimum_height=panel.setter("height"))

        def field(label, value):
            panel.add_widget(_wrapped_label(label, font_size=sp(13)))
            box = TextInput(text=str(value), multiline=False, input_filter="int",
                            size_hint_y=None, height=dp(36))
            panel.add_widget(box)
            return box

        seq = field("Input length, 20 to 500 candles", cfg["seq"])
        horizon = field("Target length, 1 to 200 candles", cfg["horizon"])

        wave = field("Elliott wave length in candles, 2 to 500 (0 = automatic)",
                     cfg.get("wave", 0))

        fast = field("Fast SMA length, 2 to 199 candles", cfg.get("sma_fast", 9))
        slow = field("Slow SMA length, 3 to 200 candles", cfg.get("sma_slow", 50))
        semi_box = field("Semi-slow SMA length, between fast and slow (for the cross feature)",
                         cfg.get("sma_semi", 21))

        stride_box = field("Stride: candles between training windows, 1 or more (0 = automatic: input length / 2)",
                           cfg.get("stride", 0) or 0)

        min_occ = field("Minimum occurrences to store a pattern (other models: minimum neighbours), 3 or more",
                        cfg.get("min_occ", 10))
        own = field("Occurrences for the pattern's own 95% bounds (UCR Suite, Matrix Profile: neighbours used)",
                    cfg.get("own_bounds", 40))
        knn_box = field("kNN-DTW: separate neighbours used, 1 or more",
                        cfg.get("knn_k", cfg.get("own_bounds", 40)))
        faiss_box = field("FAISS+DTW: separate neighbours used, 1 or more",
                          cfg.get("faiss_k", cfg.get("own_bounds", 40)))
        panel.add_widget(_wrapped_label("kNN-Corr and FAISS+Corr: minimum correlation between a window and its neighbours, 0.5 to 0.99. All windows at or above this are used; the neighbour counts above do not apply to these two models.",
                                        font_size=sp(13)))
        corr_box = TextInput(text=str(cfg.get("min_corr", 0.8)), multiline=False,
                             input_filter="float", size_hint_y=None, height=dp(36))
        panel.add_widget(corr_box)

        panel.add_widget(_wrapped_label("Timeframe", font_size=sp(13)))
        tf_row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(6))
        current_tf = cfg.get("interval", DEFAULT_TIMEFRAME)
        tf_buttons = {}
        for name in TIMEFRAMES:
            tf_buttons[name] = ToggleButton(text=name, group="timeframe",
                                            allow_no_selection=False,
                                            state="down" if name == current_tf else "normal")
            tf_row.add_widget(tf_buttons[name])
        panel.add_widget(tf_row)

        panel.add_widget(_wrapped_label("HDBSCAN band method (HDBSCAN only)",
                                        font_size=sp(13)))
        output_row = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(6))
        output_buttons = {}
        for key in ("quantile", "gaussian"):
            output_buttons[key] = ToggleButton(
                text=MODEL_NAMES[key], group="hdbscan_output", allow_no_selection=False,
                state="down" if key == self._hdbscan_output else "normal")
            output_row.add_widget(output_buttons[key])
        panel.add_widget(output_row)

        panel.add_widget(_wrapped_label("Inputs (* recommended). Highlighted = selected.",
                                        font_size=sp(13)))
        close_toggle = ToggleButton(text="Close price (price path)",
                                    state="down" if cfg.get("use_close", True) else "normal",
                                    size_hint_y=None, height=dp(34))
        panel.add_widget(close_toggle)
        from app.forecasting.features import normalize_features
        selected = normalize_features(cfg["features"])
        toggles = {}
        for key, (label, best) in FEATURES.items():
            toggles[key] = ToggleButton(text=label + (" *" if best else ""),
                                        state="down" if key in selected else "normal",
                                        size_hint_y=None, height=dp(34))
            panel.add_widget(toggles[key])
        note = _wrapped_label("Highlighted = selected", font_size=sp(12))
        panel.add_widget(note)

        def apply(*_):
            n, h = int(seq.text or 0), int(horizon.text or 0)
            if not (20 <= n <= 500 and 1 <= h <= 200):
                note.text = "Input must be 20-500 and target 1-200."
                return
            w = int(wave.text or 0)
            if not (w == 0 or 2 <= w <= 500):
                note.text = "Wave length must be 0 or 2-500."
                return
            f, s = int(fast.text or 0), int(slow.text or 0)
            semi_len = int(semi_box.text or 0)
            if not 2 <= f < s <= 200 or not f < semi_len < s:
                note.text = "SMA: 2 to 200, and fast < semi-slow < slow."
                return
            stride = int(stride_box.text or 0)
            if stride < 0:
                note.text = "Stride must be 0 (automatic) or a positive number."
                return
            m, b = int(min_occ.text or 0), int(own.text or 0)
            if not 3 <= m <= b:
                note.text = "Minimum must be 3 or more, and the bounds size not below it."
                return
            knn_k, faiss_k = int(knn_box.text or 0), int(faiss_box.text or 0)
            if min(knn_k, faiss_k) < 1:
                note.text = "kNN-DTW and FAISS+DTW neighbours must be 1 or more."
                return
            try:
                min_corr = float(corr_box.text or 0)
            except ValueError:
                min_corr = 0.0
            if not 0.5 <= min_corr <= 0.99:
                note.text = "Minimum correlation must be between 0.5 and 0.99."
                return
            chosen = [k for k, t in toggles.items() if t.state == "down"]
            use_close = close_toggle.state == "down"
            if not use_close and not chosen:
                note.text = "Select at least one input when the close price is off."
                return
            tf = next((name for name, b in tf_buttons.items() if b.state == "down"), current_tf)
            self.forecaster.cfg = {"seq": n, "horizon": h, "features": chosen, "interval": tf,
                                   "wave": w, "sma_fast": f, "sma_slow": s,
                                   "min_occ": m, "own_bounds": b, "use_close": use_close,
                                   "sma_semi": semi_len,
                                   "knn_k": knn_k, "faiss_k": faiss_k,
                                   "min_corr": min_corr, "stride": stride}
            self._save_pref("settings", self.forecaster.cfg)
            self._hdbscan_output = ("gaussian" if output_buttons["gaussian"].state == "down"
                                    else "quantile")
            self._save_pref("hdbscan_output", self._hdbscan_output)
            if self.forecaster.model in HDBSCAN_OUTPUTS:
                self.forecaster.model = self._hdbscan_output
                self._save_pref("model", self.forecaster.model)
            self.dashboard.show_message("Settings saved. Tap Train to use them.")
            modal.dismiss()

        buttons = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(8))
        buttons.add_widget(Button(text="Apply", on_release=apply))
        buttons.add_widget(Button(text="Close", on_release=lambda *_: modal.dismiss()))
        panel.add_widget(buttons)
        scroll = ScrollView(do_scroll_x=False, bar_width=dp(4))
        scroll.add_widget(panel)
        modal.add_widget(scroll)
        modal.open()

    def _model_folder(self):
        return os.path.join(self.user_data_dir, "models")

    def _show_list(self, action, typed):
        """Saved data, forecasts or models, each with Delete."""
        saved = os.path.join(self.user_data_dir, "saved")
        title, folder, names, choices = {
            "load_data": ("Saved data", saved, storage.list_saved(saved, "data.csv"),
                          (("Load", "use_data"),)),
            "load_forecast": ("Saved forecasts", saved, storage.list_saved(saved, "forecast.pkl"),
                              (("Load", "use_forecast"),)),
            "load_model": ("Saved models", self._model_folder(), list_models(self._model_folder()),
                           (("Forecast", "use_model"), ("Retrain", "retrain_model"))),
        }[action]

        modal = ModalView(size_hint=(0.94, 0.8))
        panel = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(12))
        panel.add_widget(_wrapped_label(title if names else f"{title}: none yet", font_size=sp(18)))
        rows = BoxLayout(orientation="vertical", size_hint_y=None, spacing=dp(12))
        rows.bind(minimum_height=rows.setter("height"))

        def pick(chosen, name):
            modal.dismiss()
            symbol = name.split("_")[0]
            if chosen == "use_model":
                symbol = self._forecast_target(symbol)
            self.dashboard.ticker_input.text = symbol
            self.run_action(chosen, dict(typed, tickers=symbol, file=name))

        def delete(button, name):
            if button.text != "Confirm delete":      # first tap only asks
                button.text = "Confirm delete"
                return
            modal.dismiss()
            try:
                storage.delete_file(folder, name)
                self._show_list(action, typed)
            except Exception:
                self._report_error(f"delete:{name}", "Could not delete file")

        for name in names:
            text = name
            if action == "load_forecast":
                text += "\n" + storage.describe_forecast(folder, name)
            rows.add_widget(_wrapped_label(text, font_size=sp(12)))
            buttons = BoxLayout(size_hint_y=None, height=dp(40), spacing=dp(8))
            for text, chosen in choices:
                buttons.add_widget(Button(
                    text=text, on_release=lambda *_, c=chosen, f=name: pick(c, f)))
            buttons.add_widget(Button(
                text="Delete", on_release=lambda button, f=name: delete(button, f)))
            rows.add_widget(buttons)

        scroll = ScrollView(do_scroll_x=False)
        scroll.add_widget(rows)
        panel.add_widget(scroll)
        panel.add_widget(Button(text="Close", size_hint_y=None, height=dp(44),
                                on_release=lambda *_: modal.dismiss()))
        modal.add_widget(panel)
        modal.open()

    def _forecast_target(self, model_symbol):
        """
        The coin a saved model should forecast. Its own coin if that data is on the
        dashboard, otherwise the selected coin's data (for example after Load data).
        """
        if model_symbol in self.dashboard.assets and model_symbol in self._histories:
            return model_symbol
        focus = self.dashboard.focus_symbol
        return focus if focus in self._histories else model_symbol

    def _updated_history(self, folder, symbol, forecast):
        """Saved data (if any) plus the newest candles. Works offline with saved data."""
        files = [n for n in storage.list_saved(folder, "data.csv") if n.startswith(symbol + "_")]
        old = storage.load_data(folder, files[0]) if files else None
        # No saved data: fetch the default history, so Train has enough candles.
        start = (None if old is None else
                 (old.index[-1] - datetime.timedelta(days=40)).strftime("%Y-%m-%d"))
        try:
            new = load_history(symbol, start=start)
        except Exception:
            if old is None:
                raise
            log_error(f"update:{symbol}", traceback.format_exc())
            return old
        if old is not None:
            old.attrs, attrs = {}, new.attrs
            new.attrs = {}
            new = new.combine_first(old)
            new.attrs = attrs
        return new

    # -- error reporting ----------------------------------------------------

    def _report_error(self, context, title):
        """Call from inside an except block. Logs the traceback and shows the dialog."""
        tb = traceback.format_exc()
        log_error(context, tb)
        try:
            self._show_error_dialog(title, tb)
        except Exception:
            log_error("error-dialog", traceback.format_exc())

    def _show_error_dialog(self, title, details):
        modal = ModalView(size_hint=(0.94, 0.85), auto_dismiss=False,
                          background_color=(0, 0, 0, 0.7))

        def retry():
            modal.dismiss()
            self._retry_action()

        panel = ErrorPanel(title=title, details=details,
                           on_retry=retry, on_dismiss=modal.dismiss)
        modal.add_widget(panel)
        modal.open()

    def _show_fatal(self, context, tb):
        """Full-screen error for startup failures. Never leaves a blank window."""
        log_error(context, tb)
        try:
            self._busy = False
            self._retry_action = self._bootstrap
            self._remove_screen("error")
            panel = ErrorPanel(
                title="Startup failed",
                details=tb,
                on_retry=lambda: self._retry_action(),
            )
            screen = Screen(name="error")
            screen.add_widget(panel)
            self.screen_manager.add_widget(screen)
            self.screen_manager.current = "error"
        except Exception:
            log_error("error-screen", traceback.format_exc())
            if self.root_container is not None:
                self.root_container.clear_widgets()
                self.root_container.add_widget(
                    _wrapped_label(f"Startup failed.\n\n{tb}", font_size=sp(12)))

    def _remove_screen(self, name):
        if self.screen_manager is not None and self.screen_manager.has_screen(name):
            self.screen_manager.remove_widget(self.screen_manager.get_screen(name))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

class ImportErrorApp(App):
    """Shown instead of the dashboard when the app modules fail to import."""

    title = "Crypto Forecast"
    icon = ICON_PATH

    def __init__(self, details, **kwargs):
        super().__init__(**kwargs)
        self._details = details

    def on_start(self):
        Clock.schedule_once(set_windows_icon, 0)

    def build(self):
        try:
            set_log_dir(self.user_data_dir)
            log_error("startup: import failed", self._details)

            root = BoxLayout(orientation="vertical", spacing=dp(10),
                             padding=[dp(16), dp(36), dp(16), dp(36)])
            root.add_widget(_wrapped_label("Startup failed", font_size=sp(20), bold=True))
            root.add_widget(_wrapped_label(
                "A module could not be loaded. The full error is below and saved "
                "to error.log.", font_size=sp(14), color=(0.75, 0.75, 0.75, 1)))

            scroll = ScrollView(do_scroll_x=False, bar_width=dp(6), size_hint=(1, 1))
            scroll.add_widget(_wrapped_label(self._details, font_size=sp(12)))
            root.add_widget(scroll)

            row = BoxLayout(size_hint_y=None, height=dp(52), spacing=dp(10))
            row.add_widget(Button(text="Copy", font_size=sp(16),
                                  on_release=lambda *_: _copy_to_clipboard(self._details)))
            root.add_widget(row)
            return root
        except Exception:
            # Last resort: plain label so the window is never blank.
            log_error("import-error screen", traceback.format_exc())
            return _wrapped_label(self._details, font_size=sp(12))


if __name__ == "__main__":
    _install_global_excepthook()
    if _IMPORT_ERROR is not None:
        ImportErrorApp(_IMPORT_ERROR).run()
    else:
        try:
            CryptoForecastApp().run()
        except Exception:
            log_error("app.run", traceback.format_exc())
            raise