# -*- coding: utf-8 -*-
"""写真合わせの結果を立体で表示する。撮影位置・写真・共通点を、回転・拡大しながら見られる。

QGIS の環境差で動かないことのある OpenGL は使わず、点は numpy で画像に描き、写真と枠は QPainter で重ねる。
"""
import math

import numpy as np
from qgis.PyQt.QtCore import QPointF, QRect, Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF, QTransform
from qgis.PyQt.QtWidgets import QWidget
from scipy.spatial import cKDTree

from .core.common import cpus, parallel

MAX_POINTS = 60000
LIMIT = 3.0                    # 位置が合っているとみなす、共通点の誤差(px)
THUMB = 256
BACK = (22, 40, 34)
RAMP = np.array([[49, 54, 149], [69, 140, 190], [120, 198, 160], [230, 225, 120], [240, 130, 60], [190, 30, 45]], float)
COLORS = [("photo", "写真の色"), ("height", "高さ"), ("density", "点の密度"), ("error", "再投影誤差")]


def ramp(v):
    """0〜1 を青→赤の色にする"""
    t = np.clip(v, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(t.astype(int), len(RAMP) - 2)
    f = (t - i)[:, None]
    return (RAMP[i] * (1 - f) + RAMP[i + 1] * f).astype(np.uint8)


def _quad(w, h, q):
    """幅 w・高さ h の画像を、四角形 q にはめ込む変換"""
    A, b = [], []
    for (x, y), (u, v) in zip(((0, 0), (w, 0), (w, h), (0, h)), q):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    try:
        m = np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()
    except np.linalg.LinAlgError:              # 真横から見て線になったとき
        return None
    return QTransform(m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], 1.0)


class SceneData:
    """表示に使う値。時間がかかるので、計算用のスレッドで作る。"""

    def __init__(self, project, progress):
        b, ps = project.free, project.photos
        use = [int(i) for i in project.use]

        def thumb(i):
            p = ps[i]
            a, t, c, d = p.frame
            x, y = max(int(a), 0), max(int(t), 0)
            w, h = min(int(c), p.width) - x, min(int(d), p.height) - y
            s = min(1.0, THUMB / max(w, h))
            return p.read(x, y, w, h, max(int(w * s), 2), max(int(h * s), 2), True)
        self.thumbs = parallel(thumb, use, cpus(6),
                               lambda k: progress(100 * k / len(use), f"結果の表示を準備しています（{k}/{len(use)} 枚）"))
        self.use, self.names = use, [ps[i].name for i in use]
        self.C, self.R = b.C.copy(), b.R.copy()
        # 写真の四隅を、撮影位置の少し下に置く(実際の画角の形)
        k = .16
        self.quads = []
        for q, i in enumerate(use):
            p = ps[i]
            cx, cy = p.center
            f = p.size * project.ratio
            a, t, c, d = p.frame
            uv = np.array([[a, t], [c, t], [c, d], [a, d]])
            r = np.column_stack([(uv[:, 0] - cx) / f, -(uv[:, 1] - cy) / f, -np.ones(4)])
            self.quads.append(b.C[q] + k * r @ b.R[q])
        self.quads = np.array(self.quads)
        # 点の色は、その点を写した写真の1枚から取る
        first = np.full(len(b.X), -1)
        first[b.pt[::-1]] = np.arange(len(b.pt))[::-1]
        rgb = np.full((len(b.X), 3), 160, np.uint8)
        for q, i in enumerate(use):
            m = np.nonzero((first >= 0) & (b.cam[first] == q))[0]
            if len(m):
                uv = np.column_stack([b.xy[first[m], 0], -b.xy[first[m], 1]]) * ps[i].size * project.ratio + ps[i].center
                a, t, c, d = ps[i].frame
                im = self.thumbs[q]
                u = np.clip((uv[:, 0] - a) / (c - a) * im.shape[1], 0, im.shape[1] - 1).astype(int)
                v = np.clip((uv[:, 1] - t) / (d - t) * im.shape[0], 0, im.shape[0] - 1).astype(int)
                rgb[m] = im[v, u]
        e = np.hypot(*b.residual().T)
        n = np.maximum(np.bincount(b.pt, minlength=len(b.X)), 1)
        err = np.bincount(b.pt, e, len(b.X)) / n
        X = b.X
        lo, hi = np.percentile(X, [.1, 99.9], axis=0)
        keep = np.nonzero(((X >= lo - .2) & (X <= hi + .2)).all(1))[0]
        if len(keep) > MAX_POINTS:
            keep = np.random.default_rng(0).choice(keep, MAX_POINTS, False)
        self.keep = keep
        X = X[keep]
        self.X = X
        r = cKDTree(X[:, :2]).query(X[:, :2], min(9, len(X)))[0][:, -1]
        dens = -np.log(np.maximum(r, 1e-9))

        def norm(v, lo=2, hi=98):
            a, z = np.percentile(v, [lo, hi])
            return (v - a) / max(z - a, 1e-12)
        light = np.clip(rgb[keep].astype(float) * 1.15 + 18, 0, 255).astype(np.uint8)
        self.colors = dict(photo=light, height=ramp(norm(X[:, 2])), density=ramp(norm(dens)), error=ramp(norm(err[keep], 0, 95)))
        self.center = np.array([*np.median(b.C[:, :2], 0), np.median(X[:, 2]) + .35])
        self.radius = max(float(np.abs(b.C - self.center).max()) * 1.1, float(np.percentile(np.abs(X - self.center).max(1), 90)) * 1.1, .5)
        c = np.bincount(b.cam, minlength=len(use))
        self.count = c


class SceneView(QWidget):
    picked = pyqtSignal(int)               # 写真の番号

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)
        self.data, self.mode, self.show_photos, self.current = None, "photo", True, -1
        self.pair, self.alive = None, None                 # 選択した写真の組、表示する点
        self.pix, self.hover, self._press, self._last = [], -1, None, None
        self.reset()

    def set_data(self, data):
        self.data, self.hover = data, -1
        self.pair, self.alive = None, None
        self.pix = []
        if data is not None:
            for a in data.thumbs:
                h, w = a.shape[:2]
                self.pix.append(QPixmap.fromImage(QImage(a.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)))
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.zoom, self.pan = -25.0, 35.0, 1.0, np.zeros(2)
        self.update()

    def top(self):
        """真上から見る"""
        self.yaw, self.pitch, self.zoom, self.pan = 0.0, 90.0, 1.0, np.zeros(2)
        self.update()

    def set_mode(self, m):
        self.mode = m
        self.update()

    def set_photos(self, on):
        self.show_photos = on
        self.update()

    def set_pair(self, ij, X=None, err=None, text=""):
        """選択した写真の組と、その共通点。ij が None なら解除する"""
        self.pair = None if ij is None else (tuple(ij), X, err <= LIMIT, text)
        self.update()

    def focus(self):
        """選択した組の写真と共通点を、画面いっぱいに表示する"""
        if self.data is None or not self.pair:
            return
        d, (ij, X, good, _) = self.data, self.pair
        q = [self._project(d.quads[k])[0] for k in range(len(d.use)) if d.use[k] in ij]
        p = X[good] if good.sum() > 5 else X
        if len(p):
            q.append(np.percentile(self._project(p)[0], [1, 99], axis=0))
        if not q:
            return
        q = np.vstack(q)
        lo, hi = q.min(0), q.max(0)
        k = min(max(min((self.width() - 80) / max(hi[0] - lo[0], 1), (self.height() - 170) / max(hi[1] - lo[1], 1)) * self.zoom, .3), 40) / self.zoom
        c = (lo + hi) / 2 - [self.width() / 2, self.height() / 2]
        self.pan = (self.pan - c) * k + [0, 40]
        self.zoom *= k
        self.update()

    def set_alive(self, m):
        """使わない組だけでつながっていた点を消す。m: すべての点についての、残すかどうか"""
        self.alive = None if m is None or self.data is None else m[self.data.keep]
        self.update()

    def set_current(self, i):
        self.current = i
        self.update()

    def _project(self, P):
        """立体の座標 → 画面の座標と奥行き"""
        a, p = math.radians(self.yaw), math.radians(self.pitch)
        d = (P - self.data.center) / self.data.radius
        x = d[..., 0] * math.cos(a) - d[..., 1] * math.sin(a)
        y = d[..., 0] * math.sin(a) + d[..., 1] * math.cos(a)
        z = d[..., 2]
        v = y * math.sin(p) + z * math.cos(p)
        w = y * math.cos(p) - z * math.sin(p)            # 奥が正
        s = 1 / np.maximum(3.2 + w, .3)
        k = min(self.width(), self.height()) * 2.0 * self.zoom
        return np.stack([self.width() / 2 + self.pan[0] + x * s * k, self.height() / 2 + self.pan[1] - v * s * k], -1), w

    def paintEvent(self, _):
        g = QPainter(self)
        W, H = self.width(), self.height()
        if self.data is None:
            g.fillRect(self.rect(), QColor(*BACK))
            g.setPen(QColor("#BDDFC3"))
            g.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "「写真合わせを実行」を押すと、\n撮影位置と共通点がここに表示されます。")
            return
        d = self.data
        img = np.empty((H, W, 3), np.uint8)
        img[:] = BACK
        q, w = self._project(d.X)
        o = np.argsort(-w)                                 # 遠い点から描く
        if self.alive is not None:
            o = o[self.alive[o]]
        x, y = q[o, 0].astype(int), q[o, 1].astype(int)
        c = d.colors[self.mode][o]
        if self.pair:                                      # 選択した組が目立つように、ほかの点を暗くする
            c = (c * .45 + np.array(BACK) * .55).astype(np.uint8)
        n = 2 if self.zoom < 3 else 3
        for i in range(n):
            for j in range(n):
                m = (x + i >= 0) & (x + i < W) & (y + j >= 0) & (y + j < H)
                img[y[m] + j, x[m] + i] = c[m]
        g.drawImage(0, 0, QImage(img.tobytes(), W, H, 3 * W, QImage.Format.Format_RGB888))
        g.setRenderHint(QPainter.RenderHint.Antialiasing)
        g.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        C, cw = self._project(d.C)
        Q, _ = self._project(d.quads)
        self._screen = Q
        pair = self.pair[0] if self.pair else ()
        for k in np.argsort(-cw):
            poly = QPolygonF([QPointF(*p) for p in Q[k]])
            on = d.use[k] in pair if pair else d.use[k] == self.current
            hot = k == self.hover
            if self.show_photos:
                p = self.pix[k]
                r = _quad(p.width(), p.height(), Q[k])
                if r is not None:
                    g.setTransform(r)
                    g.setOpacity(1.0 if on or hot else .25 if pair else .82)
                    g.drawPixmap(0, 0, p)
                    g.resetTransform()
                    g.setOpacity(1.0)
            g.setPen(QPen(QColor("#F39C12") if on else QColor("#FFFCDA") if hot else QColor(67, 162, 140, 90 if pair else 220), 3 if on and pair else 2.5 if on or hot else 1))
            c0 = QPointF(*C[k])
            for p in poly:
                g.drawLine(c0, p)
            g.drawPolygon(poly)
        if pair:
            self._draw_pair(g, W, H)
        k = self.hover if self.hover >= 0 else -1 if pair else next((k for k, i in enumerate(d.use) if i == self.current), -1)
        f = QFont(self.font())
        g.setFont(f)
        if k >= 0:
            self._tag(g, 10, 74 if pair else 10, f"{d.names[k]}　共通点 {d.count[k]:,}点")
        if self.mode != "photo":
            self._legend(g, W, H)

    def _draw_pair(self, g, W, H):
        """選択した組の共通点。位置の合っている点を橙色、合っていない点を赤色で示す"""
        (_, X, good, text) = self.pair
        g.setPen(Qt.PenStyle.NoPen)
        r = 1.3 if self.zoom < 2 else 2.0 if self.zoom < 6 else 3.0
        if len(X):
            q, _ = self._project(X)
            for m, c in ((good, QColor("#FFB020")), (~good, QColor("#FF3B30"))):
                p = q[m & (q[:, 0] > 0) & (q[:, 0] < W) & (q[:, 1] > 0) & (q[:, 1] < H)]
                for col, t in ((QColor(0, 0, 0, 120), r + 1), (c, r)):
                    g.setBrush(col)
                    for x, y in p.tolist():
                        g.drawEllipse(QPointF(x, y), t, t)
        g.setBrush(Qt.BrushStyle.NoBrush)
        self._tag(g, 10, 10, text)
        x, y = 14, 48
        for c, t in ((QColor("#FFB020"), f"位置の合っている共通点 {int(good.sum()):,}点"), (QColor("#FF3B30"), f"位置の合っていない共通点 {int((~good).sum()):,}点")):
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(c)
            g.drawEllipse(QPointF(x + 4, y + 9), 4.5, 4.5)
            g.setBrush(Qt.BrushStyle.NoBrush)
            g.setPen(QColor("#FFFCDA"))
            w = g.fontMetrics().horizontalAdvance(t)
            g.drawText(QPointF(x + 14, y + 14), t)
            x += w + 34

    def _tag(self, g, x, y, text):
        r = QRect(0, 0, g.fontMetrics().horizontalAdvance(text) + 16, g.fontMetrics().height() + 8)
        r.moveTopLeft(QPointF(x, y).toPoint())
        g.fillRect(r, QColor(255, 253, 246, 230))
        g.setPen(QColor("#1e3a2f"))
        g.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def _legend(self, g, W, H):
        a, b = dict(height=("低い", "高い"), density=("低密度", "高密度"), error=("小さい", "大きい"))[self.mode]
        c = ramp(np.linspace(0, 1, 120))
        x, y = 12, H - 34
        for i, v in enumerate(c):
            g.fillRect(x + 50 + i, y + 5, 1, 12, QColor(*[int(t) for t in v]))
        g.setPen(QColor("#FFFCDA"))
        g.drawText(x, y, 46, 22, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, a)
        g.drawText(x + 175, y, 60, 22, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, b)

    # ---------------------------------------------------------------- 操作
    def _hit(self, p):
        if self.data is None or not hasattr(self, "_screen"):
            return -1
        best, k = 1e9, -1
        for i, q in enumerate(self._screen):
            if QPolygonF([QPointF(*t) for t in q]).containsPoint(QPointF(p), Qt.FillRule.OddEvenFill):
                e = np.hypot(*(q.mean(0) - [p.x(), p.y()]))
                if e < best:
                    best, k = e, i
        return k

    def mousePressEvent(self, e):
        self._press = self._last = e.pos()

    def mouseMoveEvent(self, e):
        if self.data is None:
            return
        if self._last is None:
            k = self._hit(e.pos())
            if k != self.hover:
                self.hover = k
                self.update()
            return
        d = e.pos() - self._last
        self._last = e.pos()
        if e.buttons() & Qt.MouseButton.LeftButton and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.yaw += d.x() * .4
            self.pitch = min(max(self.pitch + d.y() * .4, -10), 90)
        else:
            self.pan = self.pan + [d.x(), d.y()]
        self.update()

    def mouseReleaseEvent(self, e):
        p, self._press, self._last = self._press, None, None
        if p is not None and (e.pos() - p).manhattanLength() < 5:
            k = self._hit(e.pos())
            if k >= 0:
                self.picked.emit(self.data.use[k])

    def wheelEvent(self, e):
        k = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        z = min(max(self.zoom * k, .3), 40)
        k = z / self.zoom
        c = np.array([e.position().x() - self.width() / 2, e.position().y() - self.height() / 2])
        self.pan = c - (c - self.pan) * k                  # カーソルの位置を中心に拡大する
        self.zoom = z
        self.update()

    def leaveEvent(self, _):
        self.hover = -1
        self.update()
