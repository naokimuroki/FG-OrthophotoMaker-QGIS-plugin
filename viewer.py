# -*- coding: utf-8 -*-
"""写真の表示。ホイールで拡大縮小、ドラッグで移動、クリックで位置を返す。"""
from qgis.PyQt.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from qgis.PyQt.QtWidgets import QGraphicsScene, QGraphicsView

MAX_VIEW = 6000                # 表示用に読み込む最大の幅(px)
QUICK = 1400                   # コマ送りのときに、まず読み込む幅(px)
GREEN, ORANGE, RED = QColor("#43A28C"), QColor("#F39C12"), QColor("#FF3B30")


class PhotoView(QGraphicsView):
    clicked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#1e3a2f"))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.photo, self.item, self.frame, self.marks = None, None, None, []
        self.pick, self._press, self.ties = False, None, None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self._fine)

    def set_pick(self, on):
        """クリックで位置を選ぶ状態にするか"""
        self.pick = on
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.OpenHandCursor)

    def show_photo(self, photo):
        if photo is self.photo:
            return
        self.photo, self.marks, self.frame, self.ties = photo, [], None, None
        self.timer.stop()
        self.scene().clear()
        self.item = None
        if photo is None:
            return
        self.setSceneRect(QRectF(0, 0, photo.width, photo.height))
        big = max(photo.width, photo.height)
        self._load(QUICK if big > QUICK * 1.5 else MAX_VIEW)
        if big > QUICK * 1.5:
            self.timer.start()               # 手を止めたら、細かい画像に差し替える
        self.fit()

    def _fine(self):
        if self.photo is not None:
            try:
                self._load(MAX_VIEW)
            except Exception:                # 粗い画像は出ているので、差し替えの失敗は知らせない
                pass

    def _load(self, most):
        photo = self.photo
        s = min(1.0, most / max(photo.width, photo.height))
        w, h = max(int(photo.width * s), 1), max(int(photo.height * s), 1)
        a = photo.read(0, 0, photo.width, photo.height, w, h, photo.is_color)
        if a.shape[2] == 3:
            img = QImage(a.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)
        else:
            img = QImage(a.tobytes(), w, h, w, QImage.Format.Format_Grayscale8)
        if self.item is not None:
            self.scene().removeItem(self.item)
        self.item = self.scene().addPixmap(QPixmap.fromImage(img))
        self.item.setZValue(-1)
        self.item.setTransform(self.item.transform().scale(photo.width / w, photo.height / h))
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)

    def show_ties(self, uv):
        """写真に重ねる共通点(元画像 px)。None で消す"""
        self.ties = uv
        self.viewport().update()

    def fit(self):
        if self.photo is not None:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def show_frame(self):
        if self.frame is not None:
            self.scene().removeItem(self.frame)
            self.frame = None
        if self.photo is not None:
            a, b, c, d = self.photo.frame
            pen = QPen(GREEN if self.photo.auto else ORANGE, 2)
            pen.setCosmetic(True)
            self.frame = self.scene().addRect(QRectF(a, b, c - a, d - b), pen)

    def show_marks(self, marks):
        """marks: [(名前, x, y, 色)]"""
        self.marks = marks
        self.viewport().update()

    def center_on(self, x, y, zoom=1.0):
        self.resetTransform()
        self.scale(zoom, zoom)
        self.centerOn(QPointF(x, y))

    def drawForeground(self, g, _rect):
        g.save()
        g.resetTransform()
        f = QFont(self.font())
        f.setBold(True)
        g.setFont(f)
        if self.ties is not None and len(self.ties):
            t = self.viewportTransform()
            p = self.ties * [t.m11(), t.m22()] + [t.dx(), t.dy()]
            v = self.viewport()
            p = p[(p[:, 0] > 0) & (p[:, 0] < v.width()) & (p[:, 1] > 0) & (p[:, 1] < v.height())]
            for col, w in ((QColor(0, 0, 0, 150), 5), (QColor("#4FC3F7"), 3)):
                pen = QPen(col, w)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                g.setPen(pen)
                g.drawPoints(QPolygonF([QPointF(x, y) for x, y in p.tolist()]))
        for name, x, y, color in self.marks:
            p = self.mapFromScene(QPointF(x, y))
            for col, w in ((QColor(0, 0, 0, 160), 4), (color, 2)):
                g.setPen(QPen(col, w))
                g.drawLine(p.x() - 11, p.y(), p.x() - 3, p.y())
                g.drawLine(p.x() + 3, p.y(), p.x() + 11, p.y())
                g.drawLine(p.x(), p.y() - 11, p.x(), p.y() - 3)
                g.drawLine(p.x(), p.y() + 3, p.x(), p.y() + 11)
            r = g.fontMetrics().boundingRect(name).adjusted(-4, -2, 4, 2)
            r.moveTopLeft(p)
            r.translate(9, 7)
            g.fillRect(r, QColor(255, 253, 246, 225))
            g.setPen(QColor("#1e3a2f"))
            g.drawText(r, Qt.AlignmentFlag.AlignCenter, name)
        g.restore()

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self.viewport().update()

    def wheelEvent(self, e):
        k = 1.25 if e.angleDelta().y() > 0 else .8
        z = self.transform().m11() * k
        if .01 < z < 30:
            self.scale(k, k)

    def mousePressEvent(self, e):
        self._press = e.pos()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        q, self._press = self._press, None
        if self.pick:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        if (self.pick and q is not None and e.button() == Qt.MouseButton.LeftButton and self.photo is not None
                and (e.pos() - q).manhattanLength() < 5):
            p = self.mapToScene(e.pos())
            if self.sceneRect().contains(p):
                self.clicked.emit(p.x(), p.y())
