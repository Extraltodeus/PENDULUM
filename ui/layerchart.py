import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFontMetricsF, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ui import theme

P_FLOOR = 1e-6
CHART_H = 118


def pct(p):
	if p is None:
		return "—"
	v = p * 100
	return f"{v:.0f}%" if v >= 10 else f"{v:.1f}%" if v >= 0.1 else f"{v:.2f}%" if v >= 0.01 else "<0.01%"


def draw_chart(p, r, data, hover_x=None):
	data = data or {}
	font = theme.mono(7)
	fm = QFontMetricsF(font)
	p.setFont(font)
	cap = r.top() + fm.capHeight()
	plot = QRectF(r.left() + 26, r.top() + 12, r.width() - 30, r.height() - 26)
	p.fillRect(plot, theme.qc(theme.BG))
	ylog = lambda v: plot.bottom() - plot.height() * (math.log10(max(v, P_FLOOR)) - math.log10(P_FLOOR)) / -math.log10(P_FLOOR)
	p.setPen(theme.qc(theme.DIM))
	for v, t in ((1.0, "100%"), (1e-2, "1%"), (1e-4, ".01%")):
		yy = ylog(v)
		p.fillRect(QRectF(plot.left(), yy, plot.width(), 1), theme.qc(theme.LINE))
		p.drawText(QPointF(r.left(), yy + fm.capHeight() / 2), t)
	curve = data.get("curve")
	if curve and len(curve["layers"]) > 1:
		layers, vals = curve["layers"], curve["p"]
		top = max(layers[-1], 1)
		xl = lambda l: plot.left() + plot.width() * l / top
		band = data.get("band")
		if band:
			lo, hi = band
			p.fillRect(QRectF(xl(lo), plot.top(), xl(hi) - xl(lo), plot.height()), theme.qc(theme.ACCENT, 26))
		p.setPen(QPen(theme.qc(theme.PLUS), 1.6))
		p.drawPolyline(QPolygonF([QPointF(xl(l), ylog(v)) for l, v in zip(layers, vals)]))
		if hover_x is not None and plot.left() <= hover_x <= plot.right():
			want = (hover_x - plot.left()) / max(plot.width(), 1) * top
			k = min(range(len(layers)), key=lambda j: abs(layers[j] - want))
			x, yy = xl(layers[k]), ylog(vals[k])
			p.setPen(QPen(theme.qc(theme.TEXT, 140), 1, Qt.PenStyle.DotLine))
			p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
			p.setPen(Qt.PenStyle.NoPen)
			p.setBrush(theme.qc(theme.TEXT))
			p.drawEllipse(QPointF(x, yy), 2.5, 2.5)
			label = f"L{layers[k]} · {pct(vals[k])}"
			lw = fm.horizontalAdvance(label) + 8
			lx = min(max(plot.left(), x - lw / 2), plot.right() - lw)
			p.fillRect(QRectF(lx, plot.top() + 1, lw, fm.height() + 2), theme.qc(theme.PANEL2, 230))
			p.setPen(theme.qc(theme.TEXT))
			p.drawText(QPointF(lx + 4, plot.top() + 2 + fm.ascent()), label)
		p.setPen(theme.qc(theme.MUTED))
		p.drawText(QPointF(r.left(), cap), fm.elidedText("PER LAYER · mean over the reply" if curve.get("avg") else "PER LAYER · last token written (LIVE)", Qt.TextElideMode.ElideRight, r.width()))
		p.setPen(theme.qc(theme.DIM))
		p.drawText(QPointF(plot.left(), plot.bottom() + 11), "L0")
		end = f"L{layers[-1]}"
		p.drawText(QPointF(plot.right() - fm.horizontalAdvance(end), plot.bottom() + 11), end)
		return QRectF(plot)
	bars = [(k, label, col) for k, label, col in (("ref", "neutral", theme.MUTED), ("base", "no levers", theme.TEXT), ("now", "now", theme.PLUS)) if (data.get("bars") or {}).get(k) is not None]
	p.setPen(theme.qc(theme.MUTED))
	p.drawText(QPointF(r.left(), cap), fm.elidedText("WORKSPACE BAND · profile (per layer: LIVE)", Qt.TextElideMode.ElideRight, r.width()))
	if not bars:
		return None
	step = plot.width() / len(bars)
	for n, (k, label, col) in enumerate(bars):
		x = plot.left() + step * n + step * 0.25
		yy = ylog(data["bars"][k])
		p.fillRect(QRectF(x, yy, step * 0.5, plot.bottom() - yy), theme.qc(col, 200))
		p.setPen(theme.qc(theme.DIM))
		p.drawText(QPointF(x + step * 0.25 - fm.horizontalAdvance(label) / 2, plot.bottom() + 11), label)
	return None


class LayerChart(QWidget):
	def __init__(self, parent=None):
		super().__init__(parent)
		self.setMouseTracking(True)
		self.setFixedHeight(CHART_H)
		self.data = None
		self.plot = None
		self.hover_x = None

	def set_data(self, data):
		if data != self.data:
			self.data = data
			self.update()

	def paintEvent(self, e):
		p = QPainter(self)
		p.setRenderHint(QPainter.RenderHint.Antialiasing)
		self.plot = draw_chart(p, QRectF(0, 4, self.width() - 4, self.height() - 6), self.data, self.hover_x)
		p.end()

	def mouseMoveEvent(self, e):
		x = e.position().x() if self.plot is not None and self.plot.adjusted(-4, 0, 4, 0).contains(e.position()) else None
		if x != self.hover_x:
			self.hover_x = x
			self.update()

	def leaveEvent(self, e):
		self.hover_x = None
		self.update()
