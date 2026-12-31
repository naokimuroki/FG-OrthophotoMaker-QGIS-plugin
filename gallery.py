# -*- coding: utf-8 -*-
"""写真の一覧表示。縮小した画像を、計算用のスレッドで順に読み込んで並べる。"""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor

from qgis.PyQt.QtCore import QRect, QRectF, QSize, Qt, QThread, pyqtSignal
from qgis.PyQt.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from qgis.PyQt.QtWidgets import QAbstractItemView, QListView, QListWidget, QListWidgetItem, QStyle, QStyledItemDelegate

from .viewer import ORANGE

THUMB = 400                    # 縮小した画像の長辺(px)
NAME = 22                      # 写真名の欄の高さ
ROLE = Qt.ItemDataRole.UserRole


class Loader(QThread):
    ready = pyqtSignal(str, QImage)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.todo, self.stop = deque(), False

    def ask(self, photos):
        self.todo.extend(photos)
        if self.todo and not self.isRunning():
            self.stop = False
            self.start()

    def _one(self, p):
        if self.stop:
            return
        s = min(1.0, THUMB / max(p.width, p.height))
        w, h = max(int(p.width * s), 1), max(int(p.height * s), 1)
        try:
            a = p.read(0, 0, p.width, p.height, w, h, True)
        except Exception:                                  # 読めない写真は、名前だけを表示する
            return
        self.ready.emit(p.path, QImage(a.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy())

    def run(self):
        while self.todo and not self.stop:
            q = [self.todo.popleft() for _ in range(min(len(self.todo), 12))]
            with ThreadPoolExecutor(3) as ex:
                list(ex.map(self._one, q))

    def close(self):
        self.stop = True
        self.todo.clear()
        self.wait()


class Cell(QStyledItemDelegate):
    def sizeHint(self, _o, _i):
        return self.parent().gridSize()

    def paint(self, g, opt, index):
        v = self.parent()
        i = index.data(ROLE)
        p = v.photos[i]
        r = opt.rect.adjusted(4, 4, -4, -4)
        box = QRect(r.left(), r.top(), r.width(), r.height() - NAME)
        on, sel = i == v.current, bool(opt.state & QStyle.StateFlag.State_Selected)
        g.save()
        g.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        g.fillRect(r, QColor("#43A28C") if sel else QColor("#2b4d40"))
        s = min((box.width() - 6) / p.width, (box.height() - 6) / p.height)
        w, h = p.width * s, p.height * s
        q = QRectF(box.center().x() - w / 2, box.center().y() - h / 2, w, h)
        pix = v.pix.get(p.path)
        if pix is not None:
            g.drawPixmap(q, pix, QRectF(pix.rect()))
        else:
            g.fillRect(q, QColor("#3b5f51"))
        m = v.marks.get(i)
        if m:
            x, y, sure = m
            x, y = q.left() + x * s, q.top() + y * s
            c = QColor("#5CF08A") if sure else QColor("#FFB020")
            for col, t in ((QColor(0, 0, 0, 200), 6), (c, 3)):
                g.setPen(QPen(col, t))
                g.drawLine(int(x) - 10, int(y), int(x) + 10, int(y))
                g.drawLine(int(x), int(y) - 10, int(x), int(y) + 10)
        if on:
            g.setPen(QPen(ORANGE, 3))
            g.drawRect(r.adjusted(1, 1, -2, -2))
        g.setPen(QColor("#FFFDF6"))
        t = g.fontMetrics().elidedText(p.name, Qt.TextElideMode.ElideMiddle, r.width() - 8)
        g.drawText(QRect(r.left() + 4, r.bottom() - NAME, r.width() - 8, NAME), Qt.AlignmentFlag.AlignCenter, t)
        g.restore()


class Gallery(QListWidget):
    opened = pyqtSignal(int)               # ダブルクリックした写真の番号
    current_changed = pyqtSignal(int)      # 選択した写真の番号

    def __init__(self, parent=None):
        super().__init__(parent)
        self.photos, self.pix, self.marks, self.only, self.current, self.wide = [], OrderedDict(), {}, None, -1, 190
        self._busy = False
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setMovement(QListView.Movement.Static)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setStyleSheet("QListWidget { background: #1e3a2f; }")
        self.setItemDelegate(Cell(self))
        self.loader = Loader(self)
        self.loader.ready.connect(self._got)
        self.itemDoubleClicked.connect(lambda it: self.opened.emit(it.data(ROLE)))
        self.currentItemChanged.connect(self._moved)

    def set_photos(self, photos):
        have = {p.path for p in photos}
        self.pix = OrderedDict((k, v) for k, v in self.pix.items() if k in have)
        if photos != self.photos:
            self._busy = True
            self.photos = list(photos)
            self.marks, self.only = {}, None
            self.clear()
            for i, p in enumerate(self.photos):
                it = QListWidgetItem(self)
                it.setData(ROLE, i)
                it.setToolTip(p.name)
            self._busy = False
            self._grid()
        if self.isVisible():
            self._load()

    def _load(self):
        wait = {p.path for p in self.loader.todo}
        self.loader.ask([p for p in self.photos if p.path not in self.pix and p.path not in wait])

    def _got(self, path, img):
        self.pix[path] = QPixmap.fromImage(img)
        self.viewport().update()

    def set_wide(self, w):
        """1枚の幅の目安(px)。列の数は、画面の幅から決まる"""
        self.wide = w
        self._grid()

    def _grid(self):
        w = self.viewport().width() - 2
        n = max(int(w / self.wide + .5), 1)
        c = max(w // n, 60)
        q = sorted(p.height / p.width for p in self.photos)
        r = min(max(q[len(q) // 2], .5), 1.2) if q else .75
        self.setGridSize(QSize(c, int((c - 14) * r) + NAME + 14))

    def set_marks(self, marks, only=None):
        """marks: {写真の番号: (x, y, 登録済みか)}。only: 表示する写真。None ならすべて"""
        self.marks, self.only = marks, only
        for k in range(self.count()):
            self.item(k).setHidden(only is not None and k not in only)
        self.viewport().update()

    def set_current(self, i):
        self.current = i
        if 0 <= i < self.count() and self.currentRow() != i:
            self._busy = True
            self.setCurrentRow(i)
            self._busy = False
        self.viewport().update()

    def _moved(self, it, _old):
        if it is not None and not self._busy:
            self.current_changed.emit(it.data(ROLE))

    def rows(self):
        return sorted(self.row(it) for it in self.selectedItems())

    def set_rows(self, rows):
        self._busy = True
        self.blockSignals(True)
        for k in range(self.count()):
            self.item(k).setSelected(k in rows)
        self.blockSignals(False)
        self._busy = False
        self.viewport().update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentItem() is not None:
            self.opened.emit(self.currentItem().data(ROLE))
        else:
            super().keyPressEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._grid()

    def showEvent(self, e):
        super().showEvent(e)
        self._load()
        if self.currentItem() is not None:
            self.scrollToItem(self.currentItem())
