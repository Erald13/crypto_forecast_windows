"""
Price and 200-hour forecast chart with zoom and pan.

ForecastChart has two uses:
  * Preview (default): fixed height, drawn only, used on the dashboard and detail screens.
  * Interactive (interactive=True, fill=True): fills its parent. Drag to pan, pinch to zoom.
    The zoom buttons in ChartScreen call zoom(), focus_forecast() and reset_view().

The visible window is stored in bar-index units. The y-axis is fitted to the
visible prices and the visible confidence band, so zooming in shows the detail
and the band keeps its real shape. Every point is clamped to the plot
rectangle, so nothing draws outside the chart.

History: the forecaster supplies up to CHART_HISTORY_BARS of closes. Previews
show only the last PREVIEW_HISTORY_BARS. The expanded chart opens on the last
`focus_bars` of history plus the whole forecast, and can be zoomed out or
panned back through the rest.
"""

import math

import pandas as pd

from kivy.core.text import Label as CoreLabel
from kivy.core.window import Window
from kivy.graphics import Color, Ellipse, Line, Mesh, Rectangle
from kivy.metrics import dp, sp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.widget import Widget

from app.ui.layout import (
    ACCENT,
    BAND,
    CARD,
    CHIP,
    DOWN,
    MUTED,
    UP,
    apply_background,
    fmt_price,
    fmt_ts,
    make_button,
    make_label,
    tint,
)

PREVIEW_HEIGHT_DP = 220       # smallest preview chart
PREVIEW_MAX_DP = 520
PREVIEW_WINDOW_SHARE = 0.38   # preview chart height as a share of the window
PREVIEW_HISTORY_BARS = 100  # the model input window
MIN_VISIBLE_BARS = 8        # most zoomed-in view: 8 bars (32 hours)
ZOOM_STEP = 1.5             # each +/- press changes the visible span by this factor
# (band level in %, fill colour), widest first. The layers stack, so the middle is warmest.
HEAT_LAYERS = ((80, (1.00, 0.80, 0.25, 0.14)),
               (50, (1.00, 0.55, 0.15, 0.22)),
               (20, (1.00, 0.25, 0.15, 0.35)))


def heat_bands(forecast):
    """[(low, high, colour)] for the inner bands. Empty for forecasts saved without them."""
    return [(forecast[f"lo{level}"].tolist(), forecast[f"hi{level}"].tolist(), colour)
            for level, colour in HEAT_LAYERS if f"lo{level}" in forecast]


WAVE_COLOUR = (1.0, 0.86, 0.20, 1)
SIGNAL_COLOUR = (1.0, 1.0, 1.0, 0.85)    # dashed line at the most likely move
RSI_COLOUR = (0.72, 0.55, 1.00, 1)
RSI_SMA_COLOUR = (1.00, 0.78, 0.38, 1)
RSI_SHARE = 0.28              # part of the chart height used by the RSI panel
RSI_LEVELS = (30, 50, 80)


def wave_points(forecast, shown, key="waves"):
    """[(bar, price, label)] with bar counted from the first of the `shown` history rows."""
    full = pd.Index(forecast.attrs["recent_series"]["timestamp"])
    offset = len(full) - shown
    return [(int(full.searchsorted(t)) - offset, price, label)
            for t, price, label in forecast.attrs.get(key, []) if t >= full[0]]


SMA_COLOURS = ((1.0, 0.45, 0.80, 1), (0.20, 0.85, 0.90, 1))    # fast, slow


def sma_lines(forecast, shown):
    """The two SMA series for the `shown` history rows, or [] when the feature is off."""
    sma = forecast.attrs.get("sma")
    return [values[-shown:] for values in sma[2:]] if sma else []


def rsi_series(forecast, shown):
    """[RSI, SMA of RSI] for the `shown` history rows, or [] when no RSI feature is on."""
    rsi = forecast.attrs.get("rsi")
    return [values[-shown:] for values in rsi] if rsi else []


def _hex(color):
    """(r, g, b, a) floats -> 'rrggbb' for label markup."""
    return "%02x%02x%02x" % tuple(int(round(v * 255)) for v in color[:3])


# Built from the palette so the legend can never drift from the chart colours.
LEGEND_MARKUP = (
    f"[color={_hex(ACCENT)}]Actual[/color]   "
    f"[color={_hex(UP)}]95% limits[/color]   "
    f"[color=ff8c26]Warmer: nearer the middle[/color]   "
    f"[color=cca6ff]Dashed: median[/color]   "
    f"[color=ffffff]Dashed line: likeliest move[/color]   "
    f"[color=8fbfff]Shaded: input window[/color]   "
    f"[color={_hex(WAVE_COLOUR)}]Waves[/color]   "
    f"[color={_hex(SMA_COLOURS[0])}]Fast SMA[/color]   "
    f"[color={_hex(SMA_COLOURS[1])}]Slow SMA[/color]"
)


def _flatten(points):
    flat = []
    for x, y in points:
        flat.append(x)
        flat.append(y)
    return flat


class ForecastChart(Widget):
    def __init__(self, interactive=False, fill=False, **kwargs):
        if fill:
            kwargs["size_hint_y"] = 1
        else:
            kwargs.setdefault("size_hint_y", None)
            kwargs.setdefault("height", dp(PREVIEW_HEIGHT_DP))
        super().__init__(**kwargs)

        self.interactive = interactive
        self.on_view_changed = None          # callable, set by ChartScreen
        self.value_range = None              # (min, max) of the visible prices
        self._hist, self._lower, self._upper = [], [], []
        self._actual = []                    # closes that arrived after a saved forecast
        self._heat = []                      # inner bands for the heatmap
        self._median = []                    # 50th percentile, drawn dashed
        self._waves = []                     # Elliott pivots
        self._crosses = []                   # SMA crosses
        self._rsi_marks = []                 # RSI level crosses
        self._rsi = []                       # RSI and its SMA, drawn in a lower panel
        self._smas = []                      # fast and slow SMA values
        self._sma_name = ""
        self._input_bars = 0                 # history candles the forecast was built from
        self._signal = None                  # {index, prob, direction, hours} or None
        self._view = None                    # (lo, hi) in bar units; None = full view
        self._focus_bars = None              # history bars shown by the default view
        self._touches = {}                   # uid -> (x, y) for drag and pinch
        self._pinch_dist = None
        self._last_x = None
        self.bind(pos=self._redraw, size=self._redraw)

    # -- data ----------------------------------------------------------------

    def set_series(self, history, lower, upper, focus_bars=None, actual=(), heat=(), median=(),
                   waves=(), crosses=(), smas=(), sma_name="", input_bars=0, rsi_marks=(), rsi=(),
                   signal=None):
        """
        Load the series. With focus_bars set, the default view shows only that
        many bars of history plus the whole forecast; the rest is reachable by
        zooming out or panning.
        """
        self._hist = list(history)
        self._lower = list(lower)
        self._upper = list(upper)
        self._actual = list(actual)
        self._heat = list(heat)
        self._median = list(median)
        self._waves = list(waves)
        self._crosses = list(crosses)
        self._rsi_marks = list(rsi_marks)
        self._rsi = list(rsi)
        self._signal = signal
        self._smas = list(smas)
        self._sma_name = sma_name
        self._input_bars = input_bars
        self._focus_bars = focus_bars
        self._view = None
        self._apply_default_view()

    def clear(self):
        self._hist, self._lower, self._upper = [], [], []
        self._actual = []
        self._heat = []
        self._median = []
        self._waves = []
        self._crosses = []
        self._rsi_marks = []
        self._rsi = []
        self._signal = None
        self._smas = []
        self._input_bars = 0
        self._focus_bars = None
        self._view = None
        self._redraw()

    @property
    def total_bars(self):
        return len(self._hist) + len(self._upper)

    def _full_view(self):
        return 0.0, float(self.total_bars - 1)

    def _current_view(self):
        return self._view if self._view is not None else self._full_view()

    def visible_range(self):
        """(first, last) visible bar index, or None when there is no data."""
        if self.total_bars < 2:
            return None
        return self._current_view()

    # -- zoom and pan --------------------------------------------------------

    def zoom(self, factor, anchor=0.5):
        """factor > 1 zooms out, factor < 1 zooms in. anchor is 0..1 across the plot."""
        if self.total_bars < 2:
            return
        lo, hi = self._current_view()
        span = hi - lo
        full_lo, full_hi = self._full_view()
        new_span = min(max(span * factor, MIN_VISIBLE_BARS - 1), full_hi - full_lo)
        anchor_bar = lo + span * min(max(anchor, 0.0), 1.0)
        new_lo = anchor_bar - (anchor_bar - lo) * (new_span / span)
        self._set_view(new_lo, new_lo + new_span)

    def pan_bars(self, delta):
        lo, hi = self._current_view()
        self._set_view(lo + delta, hi + delta)

    def reset_view(self):
        """Back to the default view (focus window, or everything if none)."""
        self._apply_default_view()

    def focus_forecast(self, history_bars=12):
        """Zoom to the projection with a little history before it."""
        if not self._upper or self.total_bars < 2:
            return
        self._set_view(max(0, len(self._hist) - history_bars), self.total_bars - 1)

    def _apply_default_view(self):
        """Open on the last `focus_bars` of history plus the whole forecast."""
        if self._focus_bars and self._upper and len(self._hist) > self._focus_bars:
            self._set_view(len(self._hist) - self._focus_bars, self.total_bars - 1)
        else:
            self._view = None
            self._redraw()

    def _set_view(self, lo, hi):
        full_lo, full_hi = self._full_view()
        span = hi - lo
        if span >= full_hi - full_lo:
            self._view = None
        else:
            if lo < full_lo:
                lo, hi = full_lo, full_lo + span
            if hi > full_hi:
                lo, hi = full_hi - span, full_hi
            self._view = (lo, hi)
        self._redraw()

    # -- touch: drag to pan, pinch to zoom -----------------------------------

    def on_touch_down(self, touch):
        if self.interactive and self.total_bars >= 2 and self.collide_point(*touch.pos):
            touch.grab(self)
            self._touches[touch.uid] = touch.pos
            self._last_x = touch.x
            self._pinch_dist = None
            return True
        return super().on_touch_down(touch)

    def on_touch_move(self, touch):
        if touch.grab_current is self and touch.uid in self._touches:
            self._touches[touch.uid] = touch.pos
            if len(self._touches) >= 2:
                (x1, y1), (x2, y2) = list(self._touches.values())[:2]
                dist = math.hypot(x2 - x1, y2 - y1)
                if self._pinch_dist and dist > 0:
                    frac = ((x1 + x2) / 2 - self.x) / max(self.width, 1)
                    self.zoom(self._pinch_dist / dist, anchor=frac)
                self._pinch_dist = dist
            else:
                lo, hi = self._current_view()
                plot_width = max(self.width - dp(12), 1)
                self.pan_bars(-(touch.x - self._last_x) * (hi - lo) / plot_width)
                self._last_x = touch.x
            return True
        return super().on_touch_move(touch)

    def on_touch_up(self, touch):
        if touch.grab_current is self:
            touch.ungrab(self)
            self._touches.pop(touch.uid, None)
            self._pinch_dist = None
            if self._touches:
                self._last_x = list(self._touches.values())[0][0]
            return True
        return super().on_touch_up(touch)

    # -- drawing -------------------------------------------------------------

    def _redraw(self, *_):
        self.canvas.clear()
        self.value_range = None
        self._draw()
        if callable(self.on_view_changed):
            self.on_view_changed()

    def _draw(self):
        if self.total_bars < 2 or not self._hist or not self._upper:
            return

        n_hist, n_pred = len(self._hist), len(self._upper)
        view_lo, view_hi = self._current_view()

        # Visible index ranges, padded by one bar so line ends reach the edges.
        first_h = max(0, int(math.floor(view_lo)))
        last_h = min(n_hist - 1, int(math.ceil(view_hi)))
        first_p = max(0, int(math.floor(view_lo)) - n_hist)
        last_p = min(n_pred - 1, int(math.ceil(view_hi)) - n_hist)

        visible_prices = []
        if last_h >= first_h:
            visible_prices += self._hist[first_h:last_h + 1]
            for line in self._smas:          # v == v skips missing values
                visible_prices += [v for v in line[first_h:last_h + 1] if v == v]
        if last_p >= first_p:
            visible_prices += self._lower[first_p:last_p + 1] + self._upper[first_p:last_p + 1]
            visible_prices += self._actual[first_p:last_p + 1]
        if not visible_prices:
            return

        self.value_range = (min(visible_prices), max(visible_prices))
        fit_min, fit_max = self.value_range
        span_y = fit_max - fit_min
        pad = span_y * 0.08 if span_y > 0 else max(abs(fit_max) * 0.01, 1.0)
        y_lo, y_hi = fit_min - pad, fit_max + pad

        left, right = self.x + dp(6), self.right - dp(6)
        bottom, top = self.y + dp(8), self.top - dp(8)
        rsi_bottom = rsi_top = bottom
        if self._rsi:                        # the price plot moves up to make room
            rsi_top = bottom + (top - bottom) * RSI_SHARE
            bottom = rsi_top + dp(10)
        self._plot_bottom = bottom - dp(8)   # labels of the price plot stay above this
        if right <= left or top <= bottom:
            return

        def px(i):
            t = (i - view_lo) / (view_hi - view_lo)
            return left + (right - left) * min(max(t, 0.0), 1.0)

        def py(v):
            t = (v - y_lo) / (y_hi - y_lo)
            return bottom + (top - bottom) * min(max(t, 0.0), 1.0)

        with self.canvas:
            # Quartile grid lines.
            Color(1, 1, 1, 0.07)
            for frac in (0.25, 0.5, 0.75):
                y = bottom + (top - bottom) * frac
                Line(points=[left, y, right, y], width=dp(1))

            # Shaded input window: the history candles the forecast was built from.
            if self._input_bars > 0:
                in_lo = max(view_lo, n_hist - self._input_bars)
                in_hi = min(view_hi, n_hist - 1)
                if in_hi > in_lo:
                    x0, x1 = px(in_lo), px(in_hi)
                    Color(0.55, 0.75, 1.00, 0.12)
                    Rectangle(pos=(x0, bottom), size=(x1 - x0, top - bottom))

            # "Now" divider between actual prices and the projection.
            now_x = px(n_hist - 1)
            Color(1, 1, 1, 0.15)
            Line(points=[now_x, bottom, now_x, top], width=dp(1))

            # Soft fill under the actual price line.
            if last_h >= first_h:
                verts, idx = [], []
                for k, i in enumerate(range(first_h, last_h + 1)):
                    x, y = px(i), py(self._hist[i])
                    verts += [x, y, 0, 0, x, bottom, 0, 0]
                    if k > 0:
                        a, b = 2 * (k - 1), 2 * (k - 1) + 1
                        c, d = 2 * k, 2 * k + 1
                        idx += [a, b, c, b, d, c]
                if idx:
                    Color(*tint(ACCENT, 0.10))
                    Mesh(vertices=verts, indices=idx, mode="triangles")

            # Actual price line.
            if last_h >= first_h:
                Color(*ACCENT)
                actual = [(px(i), py(self._hist[i])) for i in range(first_h, last_h + 1)]
                Line(points=_flatten(actual), width=dp(1.8))

            # Shaded band between the limits, starting at the last actual close.
            if last_p >= first_p:
                now = (px(n_hist - 1), py(self._hist[-1]))
                edges = [[now] + [(px(n_hist + j), py(limit[j])) for j in range(last_p + 1)]
                         for limit in (self._lower, self._upper)]
                verts, idx = [], []
                for k, ((x, low), (_, high)) in enumerate(zip(*edges)):
                    verts += [x, low, 0, 0, x, high, 0, 0]
                    if k > 0:
                        a, b = 2 * (k - 1), 2 * (k - 1) + 1
                        c, d = 2 * k, 2 * k + 1
                        idx += [a, b, c, b, d, c]
                Color(*BAND)
                Mesh(vertices=verts, indices=idx, mode="triangles")

                for low_band, high_band, colour in self._heat:
                    layer = [now[0], now[1], 0, 0, now[0], now[1], 0, 0]
                    for j in range(last_p + 1):
                        x = px(n_hist + j)
                        layer += [x, py(low_band[j]), 0, 0, x, py(high_band[j]), 0, 0]
                    Color(*colour)
                    Mesh(vertices=layer, indices=idx, mode="triangles")
                Color(*UP)
                for edge in edges:
                    Line(points=_flatten(edge), width=dp(1.6))

                if self._median:
                    Color(0.80, 0.65, 1.00, 1)
                    line = [now] + [(px(n_hist + j), py(v))
                                    for j, v in enumerate(self._median[:last_p + 1])]
                    for k in range(0, len(line) - 1, 6):     # 4 candles drawn, 2 skipped
                        Line(points=_flatten(line[k:k + 5]), width=dp(1.4))

                if self._actual:
                    Color(1, 1, 1, 0.95)
                    later = [now] + [(px(n_hist + j), py(v))
                                     for j, v in enumerate(self._actual[:last_p + 1])]
                    Line(points=_flatten(later), width=dp(1.8))

            for line, colour in zip(self._smas, SMA_COLOURS):
                points = [(px(i), py(line[i])) for i in range(first_h, last_h + 1)
                          if line[i] == line[i]]
                if len(points) > 1:
                    Color(*colour)
                    Line(points=_flatten(points), width=dp(1.2))

            self._draw_signal(view_lo, view_hi, px, n_hist, bottom, top)
            self._draw_waves(view_lo, view_hi, px, py)
            self._draw_crosses(view_lo, view_hi, px, py)
            self._draw_rsi(view_lo, view_hi, px, py)
            if self._rsi:
                self._draw_rsi_panel(view_lo, view_hi, px, rsi_bottom, rsi_top,
                                     first_h, last_h, n_hist)

    def _draw_signal(self, view_lo, view_hi, px, n_hist, bottom, top):
        """Dashed vertical line at the candle where up or down is most likely, with its label beside it."""
        if not self._signal:
            return
        i = n_hist + self._signal["index"]          # forecast candles follow the history
        if not view_lo <= i <= view_hi:
            return
        x = px(i)

        # Dashes drawn as short separate segments, the same way the median line is drawn.
        Color(*SIGNAL_COLOUR)
        dash, gap = dp(5), dp(4)
        y = bottom
        while y < top:
            Line(points=[x, y, x, min(y + dash, top)], width=dp(1.2))
            y += dash + gap

        # Label beside the line: to its right, or to its left when the right side is full.
        direction = self._signal["direction"]
        hours = self._signal["hours"]
        hours_text = f"{hours:g}"                   # 5 -> "5", 12.5 -> "12.5"
        text = CoreLabel(
            text=f"Probability ({direction}): {self._signal['prob']:.0f}% at next {hours_text} hours",
            font_size=sp(11), bold=True)
        text.refresh()
        width, height = text.texture.size
        gap_x = dp(6)
        tx = x + gap_x
        if tx + width > self.right:
            tx = x - gap_x - width
        tx = min(max(tx, self.x), self.right - width)
        ty = min(max(top - height - dp(2), self._plot_bottom), self.top - height)
        Color(*(UP if direction == "up" else DOWN))     # tints the white label text
        Rectangle(texture=text.texture, size=(width, height), pos=(tx, ty))

    def _draw_crosses(self, view_lo, view_hi, px, py):
        """A dot and label where SMA 9 crossed SMA 50."""
        for i, price, side in self._crosses:
            if not view_lo <= i <= view_hi:
                continue
            Color(*(UP if side > 0 else (1.0, 0.42, 0.45, 1)))
            x, y, r = px(i), py(price), dp(4)
            Ellipse(pos=(x - r, y - r), size=(2 * r, 2 * r))
            text = CoreLabel(text=f"{self._sma_name} {'up' if side > 0 else 'down'}", font_size=sp(10))
            text.refresh()
            width, height = text.texture.size
            tx = min(max(x - width / 2, self.x), self.right - width)
            ty = y - height - r if side > 0 else y + r
            Rectangle(texture=text.texture, size=(width, height),
                      pos=(tx, min(max(ty, self._plot_bottom), self.top - height)))

    def _draw_rsi(self, view_lo, view_hi, px, py):
        """A dot where RSI 14 crossed a level. Text only when zoomed in enough to read it."""
        show_text = view_hi - view_lo <= 320
        textures = {}
        for i, price, label in self._rsi_marks:
            if not view_lo <= i <= view_hi:
                continue
            up = " up " in label
            Color(*(UP if up else (1.0, 0.42, 0.45, 1)))
            x, y, r = px(i), py(price), dp(2.5)
            Ellipse(pos=(x - r, y - r), size=(2 * r, 2 * r))
            if not show_text:
                continue
            if label not in textures:
                text = CoreLabel(text=label, font_size=sp(9))
                text.refresh()
                textures[label] = text.texture
            width, height = textures[label].size
            tx = min(max(x - width / 2, self.x), self.right - width)
            ty = y - height - r if up else y + r
            Rectangle(texture=textures[label], size=(width, height),
                      pos=(tx, min(max(ty, self._plot_bottom), self.top - height)))

    def _draw_rsi_panel(self, view_lo, view_hi, px, low, high, first_h, last_h, n_hist):
        """RSI 14 and its SMA 14 on a 0-100 scale, sharing the price plot's x axis."""
        def py(v):
            return low + (high - low) * min(max(v / 100, 0.0), 1.0)

        def write(text, colour, x, y):
            label = CoreLabel(text=text, font_size=sp(9))
            label.refresh()
            Color(*colour)
            Rectangle(texture=label.texture, size=label.texture.size, pos=(x, y))
            return label.texture.size[0]

        left, right = self.x + dp(6), self.right - dp(6)
        for level in RSI_LEVELS:
            Color(1, 1, 1, 0.12)
            Line(points=[left, py(level), right, py(level)], width=dp(1))
            write(str(level), MUTED, right - dp(14), py(level))
        Color(1, 1, 1, 0.15)
        now_x = px(n_hist - 1)
        Line(points=[now_x, low, now_x, high], width=dp(1))

        for values, colour in zip(self._rsi, (RSI_COLOUR, RSI_SMA_COLOUR)):
            points = [(px(i), py(values[i])) for i in range(first_h, last_h + 1)
                      if values[i] == values[i]]          # skips missing values
            if len(points) > 1:
                Color(*colour)
                Line(points=_flatten(points), width=dp(1.2))

        for i, _, label in self._rsi_marks:               # where the SMA crossed a level
            index = int(i)
            if view_lo <= i <= view_hi and 0 <= index < len(self._rsi[1]):
                value = self._rsi[1][index]
                if value == value:
                    Color(*(UP if " up " in label else (1.0, 0.42, 0.45, 1)))
                    r = dp(2.5)
                    Ellipse(pos=(px(i) - r, py(value) - r), size=(2 * r, 2 * r))

        used = write("RSI 14", RSI_COLOUR, left, high - dp(12))
        write("SMA 14", RSI_SMA_COLOUR, left + used + dp(8), high - dp(12))

    def _draw_waves(self, view_lo, view_hi, px, py):
        """Zigzag between pivots, cut at the view edges, with wave labels."""
        Color(*WAVE_COLOUR)
        for (i0, p0, _), (i1, p1, _) in zip(self._waves, self._waves[1:]):
            a, b = max(i0, view_lo), min(i1, view_hi)
            if b <= a:
                continue
            ya, yb = (p0 + (p1 - p0) * (i - i0) / (i1 - i0) for i in (a, b))
            Line(points=[px(a), py(ya), px(b), py(yb)], width=dp(1.2))

        previous = None
        for i, price, label in self._waves:
            is_high = previous is not None and price > previous
            previous = price
            if not label or not view_lo <= i <= view_hi:
                continue
            past = label.startswith("(")        # an earlier count: smaller and fainter
            Color(*tint(WAVE_COLOUR, 0.55 if past else 1.0))
            text = CoreLabel(text=label.strip("()"), font_size=sp(11 if past else 13),
                             bold=not past)
            text.refresh()
            width, height = text.texture.size
            x = min(max(px(i) - width / 2, self.x), self.right - width)
            y = py(price) + dp(3) if is_high else py(price) - height - dp(3)
            y = min(max(y, self._plot_bottom), self.top - height)
            Rectangle(texture=text.texture, pos=(x, y), size=(width, height))


class ChartPanel(BoxLayout):
    """Card with title (and optional Expand button), preview plot, axis rows, and legend."""

    def __init__(self, on_expand=None, **kwargs):
        super().__init__(
            orientation="vertical",
            size_hint_y=None,
            padding=dp(12),
            spacing=dp(6),
            **kwargs,
        )
        apply_background(self, CARD)
        self.bind(minimum_height=self.setter("height"))

        title_row = BoxLayout(size_hint_y=None, height=dp(28), spacing=dp(8))
        self.title = make_label("", font_size=None, bold=True, height_dp=28)
        title_row.add_widget(self.title)
        if on_expand is not None:
            expand = make_button("Expand", on_release=lambda *_: on_expand(),
                                 color=CHIP, height_dp=28, font_size=sp(12))
            expand.size_hint_x = None
            expand.width = dp(92)
            title_row.add_widget(expand)

        self.chart = ForecastChart()
        Window.bind(height=self._fit_chart)    # grow and shrink with the window
        self._fit_chart()

        values_row = BoxLayout(size_hint_y=None, height=dp(20))
        self.axis_low = make_label("", font_size=sp(12), color=MUTED, height_dp=20)
        self.axis_high = make_label("", font_size=sp(12), color=MUTED, halign="right",
                                    height_dp=20)
        values_row.add_widget(self.axis_low)
        values_row.add_widget(self.axis_high)

        dates_row = BoxLayout(size_hint_y=None, height=dp(20))
        self.axis_start = make_label("", font_size=sp(12), color=MUTED, height_dp=20)
        self.axis_end = make_label("", font_size=sp(12), color=MUTED, halign="right",
                                   height_dp=20)
        dates_row.add_widget(self.axis_start)
        dates_row.add_widget(self.axis_end)

        legend = make_label(LEGEND_MARKUP, font_size=sp(11), color=MUTED, markup=True,
                            height_dp=20)

        for widget in (title_row, self.chart, values_row, dates_row, legend):
            self.add_widget(widget)

    def _fit_chart(self, *_):
        wanted = Window.height * PREVIEW_WINDOW_SHARE
        height = min(max(wanted, dp(PREVIEW_HEIGHT_DP)), dp(PREVIEW_MAX_DP))
        self.chart.height = height / (1 - RSI_SHARE) if self.chart._rsi else height

    def show_forecast(self, title, forecast):
        """Show a forecast, or an empty state when forecast is None."""
        self.title.text = title
        if forecast is None:
            self.chart.clear()
            self._fit_chart()
            for lbl in (self.axis_low, self.axis_high, self.axis_start, self.axis_end):
                lbl.text = ""
            return

        # Previews show the 100 input candles even though the forecast carries more.
        recent = forecast.attrs["recent_series"].iloc[-PREVIEW_HISTORY_BARS:]
        self.chart.set_series(
            recent["close"].tolist(),
            forecast["lower"].tolist(),
            forecast["upper"].tolist(),
            actual=forecast.attrs.get("actual", []),
            heat=heat_bands(forecast),
            median=forecast["median"].tolist() if "median" in forecast else [],
            input_bars=forecast.attrs.get("input_bars", 0),
            waves=wave_points(forecast, len(recent)),
            crosses=wave_points(forecast, len(recent), "crosses"),
            smas=sma_lines(forecast, len(recent)),
            sma_name="{}/{}".format(*(forecast.attrs.get("sma") or ("", ""))[:2]),
            rsi_marks=wave_points(forecast, len(recent), "rsi_marks"),
            rsi=rsi_series(forecast, len(recent)),
            signal=forecast.attrs.get("signal"),
        )
        self._fit_chart()                    # taller when the RSI panel is shown
        self.axis_low.text = f"LCL at {forecast.attrs.get('hours', 200)}h {fmt_price(forecast.attrs['lcl'])}"
        self.axis_high.text = f"UCL at {forecast.attrs.get('hours', 200)}h {fmt_price(forecast.attrs['ucl'])}"
        self.axis_start.text = fmt_ts(recent["timestamp"].iloc[0], short=True)
        self.axis_end.text = f"{forecast.attrs.get('hours', 200)}h end " + fmt_ts(forecast["timestamp"].iloc[-1], short=True)