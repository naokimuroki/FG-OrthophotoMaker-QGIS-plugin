# -*- coding: utf-8 -*-
"""3Dモデルの表示。回転・移動・拡大と、範囲の指定を受け付ける。"""
import math
import traceback

import numpy as np
from qgis.PyQt.QtCore import QPointF, QRect, QRectF, Qt, QThread, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from qgis.PyQt.QtWidgets import QWidget

from .core.common import Cancelled
from .core.model import BACK, facing

MODES = (("real", "元の写真"), ("photo", "オルソ画像の色"), ("shade", "陰影"), ("height", "高さ"))


class Paint(QThread):
    """表示が止まったときに、元の写真を貼り付ける。操作を妨げないよう、別のスレッドで行う"""
    ready = pyqtSignal(object, int)

    def __init__(self, parent):
        super().__init__(parent)
        self.job, self.no = None, 0

    def ask(self, painter, args, no):
        self.no = no
        self.job = painter, args, no
        if not self.isRunning():
            self.start()

    def cancel(self):
        self.no += 1
        self.job = None

    def run(self):
        while self.job is not None:
            (painter, args, no), self.job = self.job, None

            def tick():
                if self.no != no:
                    raise Cancelled()
            try:
                self.ready.emit(painter.paint(*args, tick), no)
            except Cancelled:
                pass
            except Exception:                              # オルソ画像の色で表示できているので、そのまま続ける
                traceback.print_exc()
                self.ready.emit(None, no)


class ModelView(QWidget):
    changed = pyqtSignal()                 # 見る向きや範囲が変わった
    framed = pyqtSignal(object)            # 囲んで範囲が指定された

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.data, self.mode, self.line, self.frame, self.picking = None, "real", None, None, False
        self.painter, self._wait, self._no = None, False, 0  # 元の写真を貼り付ける計算、その途中か、表示の番号
        self.az, self.tilt, self.mpp, self.pivot = 180.0, 45.0, .1, np.zeros(3)
        self._img = self._idx = self._world = self._last = self._press = self._box = None
        self._fast = self.loading = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._fine)
        self._paint = Paint(self)
        self._paint.ready.connect(self._painted)

    # ---------------------------------------------------------------- 状態
    def set_data(self, data, keep=False):
        self.data, self.loading = data, False
        self._img = None
        if data is not None and not keep:
            self.az, self.tilt = 180.0, 45.0
            self.fit()
        self._redraw()

    def set_painter(self, p):
        """元の写真を貼り付ける計算。None なら、オルソ画像の色で表示する"""
        self.painter = p
        self._redraw()

    def close_paint(self):
        self._paint.cancel()
        self._paint.wait()

    def state(self):
        return self.az, self.tilt, self.mpp, self.pivot.copy()

    def set_state(self, s):
        self.az, self.tilt, self.mpp, self.pivot = s[0], s[1], s[2], s[3].copy()
        self._redraw()

    def top(self):
        """真上から見て、全体を表示する"""
        self.az, self.tilt = 180.0, 0.0
        self.fit()

    def face_slope(self):
        """指定した範囲、または最も目立つ斜面に正対して表示する。斜面がなければ False"""
        d = self.data
        if d is None:
            return False
        if self.frame:
            self.show_frame()
            return True
        if self.line is not None:
            t = np.linspace(0, 1, 60)
            a, b = [np.asarray(self.line[k]) for k in (0, 1)]
            e = np.asarray(self.line[3]) - a
            q = (a + t[:, None, None] * (b - a) + t[None, :, None] * e).reshape(-1, 2)
            P = np.column_stack([q, d.height(q[:, 0], q[:, 1])])
            P = P[np.isfinite(P[:, 2])]
        else:
            P = d.slope()
        if P is None or len(P) < 20:
            self.az, self.tilt = 180.0, 45.0
            self.fit()
            return False
        self.az, self.tilt = facing(P)
        self.pivot = np.median(P, 0)
        u, v, _ = d.axes(self.az, self.tilt)
        a, b = [np.percentile((P - self.pivot) @ q, [1, 99]) for q in (u, v)]
        self.pivot = self.pivot + u * a.mean() + v * b.mean()
        self.mpp = max(np.ptp(a) / max(self.width(), 50), np.ptp(b) / max(self.height(), 50), d.res / 20) * 1.15
        self._redraw()
        return True

    def fit(self):
        """全体を表示する"""
        d = self.data
        if d is None:
            return
        self.pivot = np.array([(d.xmin + d.xmax) / 2, (d.ymin + d.ymax) / 2, (d.p5 + d.p95) / 2])
        u, v, _ = d.axes(self.az, self.tilt)
        q = np.array([[x, y, z] for x in (d.xmin, d.xmax) for y in (d.ymin, d.ymax) for z in (d.p5, d.p95)]) - self.pivot
        self.mpp = max(np.abs(q @ u).max() / max(self.width(), 50), np.abs(q @ v).max() / max(self.height(), 50)) * 2 * 1.03
        self._redraw()

    def set_mode(self, m):
        self.mode = m
        self._redraw()

    def set_line(self, pts):
        """地図で指定した斜面の範囲(四隅の地点)"""
        self.line = pts
        self.update()

    def set_frame(self, f):
        self.frame = f
        self.update()

    def set_picking(self, on):
        self.picking = on and self.data is not None
        self.setCursor(Qt.CursorShape.CrossCursor if self.picking else Qt.CursorShape.ArrowCursor)
        self._box = None
        self.update()

    def look(self, az, tilt):
        self._center()
        self.az, self.tilt = az % 360, min(max(tilt, 0), 90)
        self._redraw()

    def face(self):
        """画面の中央(または囲んだ範囲)に見えている斜面に正対する。できなければ False"""
        self._fine()
        if self._idx is None:
            return False
        H, W = self._idx.shape
        q = self._frame_rect() if self.frame else None
        a = (int(q.left()), int(q.right()), int(q.top()), int(q.bottom())) if q else (W // 4, W * 3 // 4, H // 4, H * 3 // 4)
        k = self._idx[max(a[2], 0):max(a[3], 0), max(a[0], 0):max(a[1], 0)]
        k = k[k >= 0]
        if len(k) < 200:
            return False
        P = self._world(k[::max(len(k) // 40000, 1)])
        self.pivot = np.median(P, 0)
        az, tilt = facing(P)
        self.az, self.tilt = (az if tilt > 2 else self.az), tilt
        self._redraw()
        return True

    def view(self):
        """見る向き。(基準の地点, 方位, 角度)"""
        return [float(self.pivot[0]), float(self.pivot[1])], float(self.az), float(self.tilt)

    def _window(self, x0, x1, y0, y1):
        """画面の範囲(画素) → 見ている面の上での範囲 (左, 右, 下, 上)。高さ0を基準とする"""
        z = self.pivot[2] * math.sin(math.radians(self.tilt))
        return [(x0 - self.width() / 2) * self.mpp, (x1 - self.width() / 2) * self.mpp,
                (self.height() / 2 - y1) * self.mpp + z, (self.height() / 2 - y0) * self.mpp + z]

    def visible(self):
        """画面に見えている範囲。何も見えていなければ None"""
        self._fine()
        if self._idx is None or not (self._idx >= 0).any():
            return None
        y, x = np.nonzero(self._idx >= 0)
        return self._window(x.min(), x.max() + 1, y.min(), y.max() + 1)

    def _frame_rect(self):
        """指定した範囲の、今の画面での四角。見る向きが違うときは None"""
        f = self.frame
        if not f or abs(f["az"] - self.az) > .01 or abs(f["tilt"] - self.tilt) > .01:
            return None
        u, v, _ = self.data.axes(self.az, self.tilt)
        d = np.array([f["center"][0] - self.pivot[0], f["center"][1] - self.pivot[1], -self.pivot[2]])
        a, b = d @ u, d @ v
        x = [self.width() / 2 + (a + t) / self.mpp for t in f["window"][:2]]
        y = [self.height() / 2 - (b + t) / self.mpp for t in f["window"][2:]]
        return QRectF(QPointF(x[0], y[1]), QPointF(x[1], y[0]))

    def show_frame(self):
        """指定した範囲を、指定したときの向きで表示する"""
        f = self.frame
        if f and self.data is not None:
            self.az, self.tilt = f["az"], f["tilt"]
            u, v, _ = self.data.axes(self.az, self.tilt)
            w = f["window"]
            z = self.pivot[2]
            c, s = math.cos(math.radians(self.tilt)), math.sin(math.radians(self.tilt))
            b = ((w[2] + w[3]) / 2 - s * z) / c if c > .05 else 0
            back = np.array([u[1], -u[0]])
            self.pivot = np.array([*(np.array(f["center"]) + (w[0] + w[1]) / 2 * u[:2] + b * back), z if c > .05 else (w[2] + w[3]) / 2])
            self.mpp = max((w[1] - w[0]) / max(self.width(), 50), (w[3] - w[2]) / max(self.height(), 50)) * 1.15
            self._redraw()

    # ---------------------------------------------------------------- 描画
    def _redraw(self):
        self._fast = False
        self._img = None
        self.update()
        self.changed.emit()

    def _quick(self):
        self._fast = True
        self._img = None
        self._timer.start(160)
        self.update()
        self.changed.emit()

    def _fine(self):
        self._timer.stop()
        if self._fast or self._img is None:
            self._fast = False
            self._render()
            self.update()

    def _render(self):
        if self.data is None or self.width() < 10 or self.height() < 10:
            return
        k = 2 if self._fast else 1
        self._no += 1
        self._paint.cancel()
        self._wait = False
        W, H = max(self.width() // k, 8), max(self.height() // k, 8)
        a, q, w = self.data.draw(self.az, self.tilt, self.pivot, self.mpp * self.width() / W, W, H, "photo" if self.mode == "real" else self.mode, 2.5e5 if self._fast else 1.6e6)
        self._img = QImage(a.tobytes(), W, H, 3 * W, QImage.Format.Format_RGB888).copy()
        if not self._fast:
            self._idx, self._world = q, w
            if self.mode == "real" and self.painter is not None:
                self._wait = True
                self._paint.ask(self.painter, (a, q, w, self.data, self.az, self.tilt, self.pivot.copy(), self.mpp), self._no)

    def _painted(self, a, no):
        if no != self._no or self._fast:
            return
        self._wait = False
        if a is not None:
            H, W = a.shape[:2]
            self._img = QImage(a.tobytes(), W, H, 3 * W, QImage.Format.Format_RGB888).copy()
        self.update()

    def _center(self):
        """回転の中心を、画面の中央に見えている地表に合わせる"""
        self._fine()
        if self._idx is None:
            return
        H, W = self._idx.shape
        r = max(min(H, W) // 12, 4)
        k = self._idx[H // 2 - r:H // 2 + r, W // 2 - r:W // 2 + r]
        k = k[k >= 0]
        if len(k):
            _, _, n = self.data.axes(self.az, self.tilt)
            # 画面上の位置を変えずに、奥行きだけを合わせる
            self.pivot = self.pivot + n * float(np.median((self._world(k) - self.pivot) @ n))

    def paintEvent(self, _):
        g = QPainter(self)
        g.fillRect(self.rect(), QColor(*BACK))
        if self.data is None:
            g.setPen(QColor("#BDDFC3"))
            g.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "3Dモデルを準備しています。" if self.loading else "「4 DSM・オルソ画像生成」でDSMを作成すると、\n3Dモデルがここに表示されます。")
            return
        if self._img is None:
            self._render()
        g.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        g.drawImage(self.rect(), self._img)
        g.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.line is not None:
            self._draw_line(g)
        q = self._frame_rect() if self.frame else None
        if q is not None:
            g.setPen(QPen(QColor("#F39C12"), 2.5))
            g.drawRect(q)
        if self._box is not None:
            g.setPen(QPen(QColor("#FFFCDA"), 1.5, Qt.PenStyle.DashLine))
            g.drawRect(QRectF(QPointF(self._box[0]), QPointF(self._box[1])))
        self._tag(g, 10, 10, f"方位 {self.az % 360:.0f}°　角度 {self.tilt:.0f}°")
        if self._wait:
            self._tag(g, 10, 38, "元の写真を貼り付けています。")
        self._scalebar(g)

    def _draw_line(self, g):
        """地図で指定した範囲を、地表に沿った線で描く"""
        u, v, _ = self.data.axes(self.az, self.tilt)
        q = QPolygonF()
        p = np.vstack([np.linspace(self.line[i], self.line[(i + 1) % 4], 80) for i in range(4)])
        z = self.data.height(p[:, 0], p[:, 1])
        for (x, y), h in zip(p, z):
            if np.isfinite(h):
                d = np.array([x, y, h]) - self.pivot
                q.append(QPointF(self.width() / 2 + d @ u / self.mpp, self.height() / 2 - d @ v / self.mpp))
        g.setPen(QPen(QColor("#C0392B"), 2.5))
        g.drawPolyline(q)

    def _tag(self, g, x, y, text):
        r = QRect(0, 0, g.fontMetrics().horizontalAdvance(text) + 16, g.fontMetrics().height() + 8)
        r.moveTopLeft(QPointF(x, y).toPoint())
        g.fillRect(r, QColor(255, 253, 246, 230))
        g.setPen(QColor("#1e3a2f"))
        g.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def _scalebar(self, g):
        t = self.mpp * self.width() * .2
        k = 10 ** math.floor(math.log10(t))
        t = next(v * k for v in (5, 2, 1) if v * k <= t)
        x, y, w = 14, self.height() - 16, t / self.mpp
        g.setPen(QPen(QColor("#FFFCDA"), 2))
        g.drawPolyline(QPolygonF([QPointF(x, y - 6), QPointF(x, y), QPointF(x + w, y), QPointF(x + w, y - 6)]))
        g.drawText(QPointF(x + w + 8, y), f"{t:g} m")

    # ---------------------------------------------------------------- 操作
    def mousePressEvent(self, e):
        if self.data is None:
            return
        self._last = e.pos()
        if self.picking and e.button() == Qt.MouseButton.LeftButton:
            self._box = [e.pos(), e.pos()]
        else:
            self._center()

    def mouseMoveEvent(self, e):
        if self.data is None or self._last is None:
            return
        if self._box is not None:
            self._box[1] = e.pos()
            return self.update()
        d = e.pos() - self._last
        self._last = e.pos()
        if e.buttons() & Qt.MouseButton.LeftButton and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.az = (self.az + d.x() * .4) % 360
            self.tilt = min(max(self.tilt - d.y() * .4, 0), 90)
        else:
            u, v, _ = self.data.axes(self.az, self.tilt)
            self.pivot = self.pivot - u * d.x() * self.mpp + v * d.y() * self.mpp
        self._quick()

    def mouseReleaseEvent(self, e):
        self._last = None
        if self._box is None:
            return self._fine() if self.data is not None else None
        a, b = self._box
        self._box = None
        x, y = sorted((a.x(), b.x())), sorted((a.y(), b.y()))
        if x[1] - x[0] > 8 and y[1] - y[0] > 8:
            self._fine()
            c, az, tilt = self.view()
            f = dict(center=c, az=az, tilt=tilt, window=self._window(*x, *y))
            self.set_picking(False)
            self.framed.emit(f)
        self.update()

    def wheelEvent(self, e):
        if self.data is None:
            return
        k = 1 / 1.15 if e.angleDelta().y() > 0 else 1.15
        m = min(max(self.mpp * k, self.data.res / 40), 1e4)
        x, y = e.position().x() - self.width() / 2, self.height() / 2 - e.position().y()
        u, v, _ = self.data.axes(self.az, self.tilt)
        self.pivot = self.pivot + (u * x + v * y) * (self.mpp - m)     # カーソルの位置を中心に拡大する
        self.mpp = m
        self._quick()

    def resizeEvent(self, _):
        self._img = None
        self._paint.cancel()
