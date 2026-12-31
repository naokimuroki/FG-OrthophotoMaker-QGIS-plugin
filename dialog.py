# -*- coding: utf-8 -*-
import csv
import datetime
import math
import os
import re

import numpy as np
from osgeo import gdal
from qgis.core import (Qgis, QgsApplication, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsCsException, QgsPointXY,
                       QgsProject, QgsRasterLayer, QgsUnitTypes)
from qgis.gui import QgsMapToolEmitPoint, QgsProjectionSelectionWidget, QgsRubberBand, QgsVertexMarker
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
                                 QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                                 QButtonGroup, QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSlider, QSplitter, QTableWidget,
                                 QStackedWidget, QTableWidgetItem, QTabWidget, QToolButton, QToolTip, QVBoxLayout, QWidget)

from . import gsidem
from .core import oblique, pipeline as pl
from .core.detail import Painter
from .core.model import Model
from .core.common import SfmError, sub
from .core.photo import Photo, fix_frames, norm_to_full
from .gallery import Gallery
from .modelview import MODES, ModelView
from .scene import COLORS, LIMIT, SceneData, SceneView
from .viewer import GREEN, ORANGE, RED, PhotoView
from .worker import Worker

GDAL_WKT = QgsCoordinateReferenceSystem.WktVariant.WKT_PREFERRED_GDAL
HERE = os.path.dirname(__file__)
AUTO = os.path.join(QgsApplication.qgisSettingsDirPath(), "fg_orthophoto_maker")        # 自動保存の場所
NUMBERS = ("focal", "film", "geoid", "sxy", "sz", "res_o", "res_d", "fill", "res_s", "angle")     # 保存する数値の欄
IMAGES = "画像ファイル (*.tif *.tiff *.jpg *.jpeg *.png *.jp2);;全てのファイル (*)"
SURE, MAYBE = .75, .6           # 自動で見つけた位置の相関。これ以上なら 確か / 要確認
GALLERY = 4                     # 右側の表示のうち、写真の一覧の番号
ROLES = [("control", "計算"), ("check", "検証"), ("off", "不使用")]
HELP = {
    "focal": "<b>レンズの焦点距離</b><br>撮影に使用したレンズの焦点距離です（例：152.8 mm）。"
        "写真の余白に印字された値や、撮影記録に記載された値を入力してください。実際と異なる値を入力すると、高さの縮尺に誤差が生じます。",
    "film": "<b>フィルムの画像サイズ</b><br>フィルムのうち、実際に写真が写っている四角形（画像枠）の実寸です。"
        "レンズの焦点距離と組み合わせて、写真に写る範囲の角度を求めるために使用します。画像枠が長方形の場合は、長辺の長さを入力してください。",
    "frame": "<b>画像枠の設定</b><br>スキャンした画像のうち、実際に写真が写っている範囲です。"
        "画像枠の中心をレンズの中心とみなして計算するため、位置がずれていると、結果の精度が低下します。<br>"
        "緑色の枠線は、自動で検出された画像枠です。橙色の枠線は、自動検出されなかった場合に仮に指定されている場合、あるいは手動で指定した場合に表示されます。",
    "geoid": "<b>差し引くジオイド高</b><br>写真に記録された高さは、多くの場合楕円体高です。ジオイド高を差し引いて標高に変換します。"
        "「自動取得する」を押すと、国土地理院のサイトからAPI取得した値が入力されます。<br>"
        "写真の高さがすでに標高で記録されている場合は、0のままにしてください。",
    "pair": "<b>写真合わせに使用する写真の組</b><br>組を選択すると、右の画面で、組になった2枚の写真が橙色の枠で示され、共通点が強調されます。"
        "位置の合っている共通点は橙色、位置の合っていない共通点は赤色で表示されます。<br>"
        "「使用」のチェックを外すと、その組だけでつながっていた共通点が、右の画面から消えます。続けて「写真合わせを実行」を押すと、その組を使用せずに、撮影位置と傾きが計算し直されます。"
        "なお、ほかの組でも確認されている共通点は、チェックを外しても残ります。<br>"
        "「誤差」は、2枚の写真から求めた共通点の位置の、写真の上でのずれの中央値です。誤差がほかの組より大きい組や、共通点が地表から離れて散らばっている組は、異なる場所を誤って対応させている可能性があります。"
        "ただし、組を多く除外すると、写真同士のつながりが弱くなり、写真合わせに使用できない写真が生じるおそれがあります。",
    "way": "<b>地図に合わせる方法</b><br>「基準点を使用しない」では、写真に記録された位置情報を使用します。操作は簡単ですが、精度は、記録された値の精度に左右されます。<br>"
        "「基準点を使用する」では、写真と地図の両方で位置の分かる地点を登録し、その座標に合わせます。登録の手間はかかりますが、位置情報のない空中写真も地図に合わせることができ、検証用の基準点で精度を確認できます。",
    "gps": "<b>写真の位置情報（GNSS）による位置合わせ</b><br>ドローンの写真などに記録された撮影位置（GNSS、RTK）を使用して、地図に合わせます。"
        "残る誤差は、RTKを使用した写真で数cm程度、通常のGNSSでは水平、高さともに数m程度が目安です。",
    "gcp": "<b>基準点の登録方法</b><br>1. 「基準点（GCP）を追加」を押し、現在も位置が変わっていない地点を、右の写真からクリックします。"
        "目的の写真は、「写真の一覧から探す」を押して選択できます。ほかの写真での位置は、自動で検出されます。<br>2. プラグインの画面が隠れ、QGISキャンバスが表示されます。"
        "同じ地点をクリックすると、国土地理院の標高タイルから標高が取得され、プラグインの画面に戻ります。<br>基準点は3点以上必要です。"
        "6点以上を、写真全体の四隅と中央に分散させて登録することを推奨します。"
        "また、標高の低い地点と高い地点の両方に登録すると、高さの精度が安定します。",
    "role": "<b>基準点の用途</b><br>「計算」に設定した基準点は、地図に合わせる計算に使用されます。"
        "「検証」に設定した基準点は、計算には使用されず、残差だけが表示されます。"
        "計算に使用していない基準点の残差を確認することで、精度を客観的に評価できます。",
    "sigma": "<b>基準点の想定誤差</b><br>登録した基準点の位置と標高に、どの程度の誤差が含まれるかを表します。"
        "値を小さくすると、基準点に近づくように調整されます。ただし、基準点に誤りがある場合は、その影響を強く受けます。"
        "値を大きくすると、写真同士の整合性が優先されます。ただし、基準点との差は大きくなります。"
        "地図から読み取った基準点では2 m程度、測量した基準点では0.05 m程度が目安です。",
    "size": "<b>高さの計算に使用する画像サイズ</b><br>高さの計算に使用する画像の大きさを画像枠の幅で表します。"
        "大きいサイズを選択すると、細かな地形を表現できます。ただし、処理時間は、おおむね画素数に比例して長くなります。"
        "元の画像より大きいサイズを選択した場合は、元の画像の大きさで計算されます。",
    "fill": "<b>欠損値を補間する幅</b><br>高さを求められなかった箇所（欠損値）のうち、この画素数より狭い隙間を、周囲の高さから補間します。"
        "値を大きくすると、欠損値が少なくなります。ただし、補間された箇所の高さは、実際の地形と異なる可能性があります。"
        "なお、海などの広い欠損値は、補間されずに残ります。",
    "slope": "<b>斜面の範囲</b><br>「地図で指定」では、斜面を正面から見たときの、下端の線の両端と、上端にある地点を、QGISキャンバスでクリックします。"
        "範囲の外にある樹木などは、斜面を隠さないように計算から除外されます。<br>"
        "「3Dモデルで指定」では、右ビューワの3Dモデルにおいて、見たい向きに回転させてから、出力する範囲をドラッグして囲みます。囲んだときの向きのまま、画像が出力されます。<br>"
        "指定をやり直すときは、もう一度指定してください。指定を取り消すときは、「範囲の指定を解除」を押してください。",
    "angle": "<b>投影する向き</b><br>「DSMから自動で決定」を選択すると、地図で指定した範囲のDSMに最も合う角度が使用されます。この場合、斜面上の長さを実際の長さに近い縮尺で表示できます。<br>"
        "「角度を数値で指定」では、画像を投影する面の、水平からの角度を入力します。0°では真下を見た画像、90°では真横から見た画像になります。<br>"
        "「3Dモデルの表示と同じ向き」では、右ビューワの3Dモデルに表示されている向きのまま出力します。範囲を指定していない場合は、画面に見えている範囲が出力されます。<br>"
        "なお、真下を撮影した写真だけを使用している場合は、急な面ほど写っている画素が少ないため、画像が不鮮明になります。",
}


def button(text, slot, kind=None):
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    b.setAutoDefault(False)
    b.clicked.connect(lambda _=False: slot())
    return b


def dspin(v, lo, hi, step, dec, suffix=""):
    s = QDoubleSpinBox()
    s.setDecimals(dec)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setValue(v)
    return s


def sub_label(text):
    b = QLabel(text)
    b.setProperty("kind", "sub")
    b.setWordWrap(True)
    return b


class Item(QTableWidgetItem):
    """数値の順に並べ替えられる欄"""

    def __lt__(self, o):
        a, b = self.data(Qt.ItemDataRole.UserRole + 1), o.data(Qt.ItemDataRole.UserRole + 1)
        return a < b if a is not None and b is not None else super().__lt__(o)


def item(text, value, right=False):
    i = Item(str(text))
    i.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    i.setData(Qt.ItemDataRole.UserRole + 1, value)
    if right:
        i.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return i


class Info(QToolButton):
    def __init__(self, key):
        super().__init__()
        self.setText("ⓘ")
        self.setProperty("kind", "info")
        self.setToolTip(HELP[key])
        self.clicked.connect(lambda: QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()), HELP[key],
                                                       self, self.rect(), 20000))


def row(*w):
    b = QWidget()
    h = QHBoxLayout(b)
    h.setContentsMargins(0, 0, 0, 0)
    for x in w:
        h.addWidget(x) if x is not None else h.addStretch(1)
    return b


def table(heads, stretch=0):
    t = QTableWidget(0, len(heads))
    t.setHorizontalHeaderLabels(heads)
    t.verticalHeader().hide()
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setAlternatingRowColors(True)
    h = t.horizontalHeader()
    h.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    h.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    return t


def cell(text, edit=False, right=False):
    i = QTableWidgetItem(str(text))
    f = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
    i.setFlags(f | Qt.ItemFlag.ItemIsEditable if edit else f)
    if right:
        i.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    return i


def nice(v):
    """v 以上の切りのよい値"""
    e = 10 ** math.floor(math.log10(v))
    return next(k * e for k in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * e >= v * .97)


class MainDialog(QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface, self.canvas = iface, iface.mapCanvas()
        self.photos, self.project, self.gcps, self.score = [], None, [], {}
        self.resid, self.placed, self.worker, self.new = {}, None, None, None
        self.marks, self.mode, self._busy, self._crs = [], None, False, None
        self.bar_item, self._away = None, False
        self.slope, self.band = [], None
        self.off, self.pair, self._ph = set(), None, ""         # 使わない写真の組、選択した組、クリックを待つ間の案内
        self._tab, self.looks, self._album, self._where = 0, {}, False, (None, {})     # 開いているタブ、タブごとの3Dモデルの向き、一覧を開いているか、予測した位置
        self.frame, self.model_key, self.paint_key = None, None, None                  # 3Dモデルで囲んだ範囲、読み込んだDSM
        self.file, self.made, self.fit_text = None, {}, []     # プロジェクトファイル、作成したファイル、地図合わせの説明
        self.auto = f"{datetime.datetime.now():%Y%m%d_%H%M%S}.fgsfm"           # 自動保存のファイル名
        self.tool = QgsMapToolEmitPoint(self.canvas)
        self.tool.canvasClicked.connect(self._map_clicked)
        self.setWindowTitle("FG Orthophoto Maker")
        self.setWindowFlags(Qt.WindowType.Window)
        with open(os.path.join(HERE, "theme.qss"), encoding="utf-8") as f:
            self.setStyleSheet(f.read())
        self._ui()
        self._page(0)
        self.resize(1300, 860)
        self._refresh()

    # ================================================================ 画面
    def _ui(self):
        self.tabs = QTabWidget()
        self.model = ModelView()
        self.model.framed.connect(self._set_frame)
        for name, w in (("1 写真取込", self._tab_photo()), ("2 写真合わせ", self._tab_align()),
                        ("3 地図合わせ", self._tab_gcp()), ("4 DSM・オルソ画像生成", self._tab_out()),
                        ("5 斜め画像", self._tab_slope())):
            s = QScrollArea()
            s.setWidgetResizable(True)
            s.setWidget(w)
            self.tabs.addTab(s, name)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.album = Gallery()
        self.album.opened.connect(self._open)
        self.album.current_changed.connect(self.pick_set)
        self.album.itemSelectionChanged.connect(self._album_rows)
        self.view = PhotoView()
        self.view.clicked.connect(self._photo_clicked)
        self.scene = SceneView()
        self.scene.picked.connect(self._scene_picked)
        self.pick = QComboBox()
        self.pick.setMinimumWidth(240)
        self.pick.currentIndexChanged.connect(self._show_photo)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setMinimumHeight(36)
        right = QWidget()
        v = QVBoxLayout(right)
        v.setContentsMargins(0, 0, 0, 0)
        self.b_photo, self.b_scene, self.b_model, self.b_slope, self.b_album = [
            button(t, lambda k=k: self._page(k), "light") for k, t in enumerate(("写真", "写真合わせの結果", "3Dモデル", "斜め画像", "写真の一覧"))]
        self.b_slope.hide()
        for b in (self.b_photo, self.b_album, self.b_scene, self.b_model, self.b_slope):
            b.setCheckable(True)
        v.addWidget(row(self.b_photo, self.b_album, self.b_scene, self.b_model, self.b_slope, None))
        self.b_prev, self.b_next = [button(t, lambda k=k: self._step(k), "light") for k, t in ((-1, "◀"), (1, "▶"))]
        for b, t in ((self.b_prev, "前の写真を表示します。押し続けると、連続して切り替わります。"), (self.b_next, "次の写真を表示します。押し続けると、連続して切り替わります。")):
            b.setAutoRepeat(True)
            b.setAutoRepeatInterval(180)
            b.setToolTip(t)
        self.l_no = QLabel("")
        self.c_tie = QCheckBox("共通点を表示する")
        self.c_tie.toggled.connect(lambda _: self._draw_ties())
        p1 = QWidget()
        q = QVBoxLayout(p1)
        q.setContentsMargins(0, 0, 0, 0)
        q.addWidget(row(self.b_prev, self.pick, self.b_next, self.l_no, button("全体を表示", self.view.fit, "light"), self.c_tie, None))
        q.addWidget(self.view, 1)
        self.c_color = QComboBox()
        for k, t in COLORS:
            self.c_color.addItem(t, k)
        self.c_color.currentIndexChanged.connect(lambda _: self.scene.set_mode(self.c_color.currentData()))
        self.c_thumb = QCheckBox("写真を表示する")
        self.c_thumb.setChecked(True)
        self.c_thumb.toggled.connect(self.scene.set_photos)
        p2 = QWidget()
        q = QVBoxLayout(p2)
        q.setContentsMargins(0, 0, 0, 0)
        self.b_unpair = button("組の選択を解除", self._pair_clear, "light")
        self.b_unpair.hide()
        self.b_focus = button("選択した組を拡大", self.scene.focus, "light")
        self.b_focus.hide()
        q.addWidget(row(QLabel("点の表示色"), self.c_color, self.c_thumb, button("斜めから表示", self.scene.reset, "light"),
                        button("真上から表示", self.scene.top, "light"), self.b_focus, self.b_unpair, None))
        q.addWidget(self.scene, 1)
        self.stack = QStackedWidget()
        self.stack.addWidget(p1)
        self.stack.addWidget(p2)
        self.c_mode = QComboBox()
        for k, t in MODES:
            self.c_mode.addItem(t, k)
        self.c_mode.currentIndexChanged.connect(lambda _: self.model.set_mode(self.c_mode.currentData()))
        p3 = QWidget()
        q = QVBoxLayout(p3)
        q.setContentsMargins(0, 0, 0, 0)
        q.addWidget(row(QLabel("表示色"), self.c_mode, button("全体を表示", self.model.fit, "light"), button("真上から表示", self.model.top, "light"),
                        button("斜面に正対", self._face, "light"), None))
        q.addWidget(self.model, 1)
        self.stack.addWidget(p3)
        self.v_slope = PhotoView()
        self.stack.addWidget(self.v_slope)
        self.wide = QSlider(Qt.Orientation.Horizontal)
        self.wide.setRange(100, 420)
        self.wide.setValue(190)
        self.wide.setFixedWidth(150)
        self.wide.valueChanged.connect(self.album.set_wide)
        self.c_only = QCheckBox("選択した基準点が写っている写真だけを表示する")
        self.c_only.toggled.connect(lambda _: self._album_marks())
        p5 = QWidget()
        q = QVBoxLayout(p5)
        q.setContentsMargins(0, 0, 0, 0)
        q.addWidget(row(QLabel("写真の表示サイズ"), self.wide, self.c_only, None))
        q.addWidget(self.album, 1)
        self.stack.addWidget(p5)
        v.addWidget(self.stack, 1)
        v.addWidget(self.hint)
        sp = QSplitter()
        sp.addWidget(self.tabs)
        sp.addWidget(right)
        sp.setSizes([690, 590])
        right.setContentsMargins(8, 0, 0, 0)
        self.bar = QProgressBar()
        self.bar.setValue(0)
        self.msg = QLabel("")
        self.b_stop = button("中止", self._cancel, "light")
        self.b_stop.setEnabled(False)
        v = QVBoxLayout(self)
        v.addWidget(sp, 1)
        v.addWidget(self.msg)
        v.addWidget(row(self.bar, self.b_stop, button("プロジェクトを開く", self._load, "light"),
                        button("プロジェクトを保存", self._save, "light")))

    def _page(self, k):
        """右側の表示を切り替える。0: 写真、1: 写真合わせの結果、2: 3Dモデル、3: 斜め画像、4: 写真の一覧"""
        self.stack.setCurrentIndex(k)
        self.b_photo.setChecked(k == 0)
        self.b_scene.setChecked(k == 1)
        self.b_model.setChecked(k == 2)
        self.b_slope.setChecked(k == 3)
        self.b_album.setChecked(k == GALLERY)
        if k in (0, GALLERY):
            self._album = k == GALLERY
            self._album_marks()
        if k == 2:
            self._model_load()
        elif self.model.picking:
            self.model.set_picking(False)
            self.b_box.setChecked(False)
        self._hint_default()

    def _hint_pick(self, text):
        """写真でのクリックを待つ間の案内。一覧を開いて写真を選び直しても、続きから指定できる"""
        self._ph = text
        self._hint_default()

    def _hint_default(self):
        k = self.stack.currentIndex()
        if self.mode and k == 0 and self._ph:
            return self.hint.setText(self._ph)
        if k == GALLERY:
            t = "指定する地点が写っている写真を、<b>ダブルクリック</b>して開いてください。" if self.mode and self._ph else "写真をダブルクリックすると、拡大して表示されます。"
            if self.album.marks:
                t += "緑色の印は、選択した基準点の登録済みの位置です。橙色の印は、計算で推定した、まだ登録されていない位置です。"
            elif not self.mode:
                t += "Ctrlキー（MacではCommandキー）またはShiftキーを押しながらクリックすると、複数の写真を選択できます。"
            return self.hint.setText(t)
        turn = "ドラッグで回転、Shiftキーを押しながらドラッグで移動、ホイールで拡大・縮小できます。"
        self.hint.setText("出力する範囲を、<b>ドラッグして囲んで</b>ください。見る向きを変える場合は、もう一度「3Dモデルで指定」を押して、範囲の指定を中断してください。" if self.model.picking else
                          turn + "左の一覧で写真の組を選択すると、共通点が強調されます。写真をクリックすると、その写真が表示されます。" if k == 1 else
                          turn + "「斜面に正対」を押すと、画面の中央に見えている斜面を、正面から見た向きになります。" if k == 2 else
                          "ホイールで拡大・縮小、ドラッグで移動できます。")

    def _tab_changed(self, k):
        self._stop_pick()
        if self._tab in (3, 4) and self.model.data is not None:
            self.looks[self._tab] = self.model.state()
        self._tab = k
        if k in (3, 4):
            self._page(2)
            self._look()
        else:
            self._page(1 if k == 1 else GALLERY if self._album else 0)

    def _look(self):
        """3Dモデルの最初の向き。4は真上から、5は斜面に正対。2回目からは、前に見ていた向きに戻す"""
        k = self.tabs.currentIndex()
        if self.model.data is None or k not in (3, 4) or self.stack.currentIndex() != 2:
            return
        self.stack.layout().activate()
        if k in self.looks:
            self.model.set_state(self.looks[k])
        elif k == 3:
            self.model.top()
        elif not self.model.face_slope():
            self.msg.setText("はっきりした斜面が見つからなかったため、3Dモデルを南側の斜め上から表示しています。")

    # ---------------------------------------------------------------- 写真の一覧
    def pick_set(self, i):
        self.pick.setCurrentIndex(i)

    def _open(self, i):
        """一覧でダブルクリックした写真を、拡大して表示する。基準点を選択していれば、その位置を中央に表示する"""
        self.pick.setCurrentIndex(i)
        m = self.album.marks.get(i)
        self._page(0)
        if m:
            self.view.center_on(m[0], m[1], max(self.view.transform().m11(), .5))

    def _album_rows(self):
        """一覧表示で選択した写真を、左の表でも選択する"""
        if not self._busy and not self.album._busy:
            self._busy = True
            self.t_photo.clearSelection()
            mode = self.t_photo.selectionMode()
            self.t_photo.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
            for r in self.album.rows():
                self.t_photo.selectRow(r)
            self.t_photo.setSelectionMode(mode)
            self._busy = False

    def _album_marks(self):
        """選択した基準点の位置を、一覧の写真に示す"""
        r, m = self.t_gcp.currentRow(), {}
        g = self.gcps[r] if self.tabs.currentIndex() == 2 and 0 <= r < len(self.gcps) else None
        if g is not None:
            key = id(self.project), id(g), str(sorted(g.obs.items()))
            if self._where[0] != key:
                self._where = key, self.project.where(g.obs) if self._aligned() else {}
            m = {i: (x, y, False) for i, (x, y) in self._where[1].items()}
            m.update({i: (x, y, True) for i, (x, y) in g.obs.items()})
        self.c_only.setVisible(self.tabs.currentIndex() == 2)
        self.c_only.setEnabled(g is not None)
        self.album.set_marks(m, set(m) if g is not None and self.c_only.isChecked() else None)
        if self.stack.currentIndex() == GALLERY:
            self._hint_default()

    # ---------------------------------------------------------------- 写真の組
    def _pair_at(self, r):
        it = self.t_pair.item(r, 1)
        return tuple(it.data(Qt.ItemDataRole.UserRole)) if it is not None else None

    def _pair_row(self):
        """選択した組の写真と共通点を、右の画面で強調する"""
        if self._busy or not self._aligned():
            return
        r = self.t_pair.currentRow()
        self.pair = self._pair_at(r) if r >= 0 and self.t_pair.selectedItems() else None
        self._pair_show()
        if self.pair and self.stack.currentIndex() != 1:
            self._page(1)

    def _pair_show(self):
        self.b_unpair.setVisible(self.pair is not None)
        self.b_focus.setVisible(self.pair is not None)
        if self.pair is None:
            self.scene.set_pair(None)
        else:
            i, j = self.pair
            t = f"{self.photos[i].name} – {self.photos[j].name}"
            if self.pair in self.off:                      # 使わない組の共通点は表示しない
                self.scene.set_pair(self.pair, np.zeros((0, 3)), np.zeros(0), t + "（使用しない組）")
            else:
                X, e, _ = self.project.pair_points(self.pair)
                if not {i, j} <= {int(k) for k in self.project.use}:
                    t += "（撮影位置が求められていない写真を含む組）"
                self.scene.set_pair(self.pair, X, e, t)
        self._draw_ties()

    def _pair_clear(self):
        self.t_pair.clearSelection()
        self.t_pair.setCurrentCell(-1, -1)
        self.pair = None
        self._pair_show()

    def _pair_use(self, pairs, on):
        """写真の組を、写真合わせに使用するかどうかを切り替える"""
        self.off = self.off - set(pairs) if on else self.off | set(pairs)
        self._busy = True
        for r in range(self.t_pair.rowCount()):
            self.t_pair.item(r, 0).setCheckState(Qt.CheckState.Unchecked if self._pair_at(r) in self.off else Qt.CheckState.Checked)
            self.t_pair.item(r, 0).setData(Qt.ItemDataRole.UserRole + 1, int(self._pair_at(r) not in self.off))
        self._busy = False
        self.scene.set_alive(self.project.alive(self.off) if self.off else None)
        self._pair_show()
        self._off_note()

    def _off_note(self):
        t = f"使用しない組は、{len(self.off)} 組です。" if self.off else ""
        if self._aligned() and self.off != self.project.off:
            t += "<span style='color:#C0392B'>変更した内容は、まだ写真合わせに反映されていません。反映するには、「写真合わせを実行」を押してください。</span>"
        self.l_off.setText(t)
        self.l_off.setVisible(bool(t))

    def _pair_check(self, it):
        if not self._busy and it.column() == 0:
            self._pair_use([self._pair_at(it.row())], it.checkState() == Qt.CheckState.Checked)

    def _pair_drop(self):
        q = [self._pair_at(r) for r in sorted({i.row() for i in self.t_pair.selectedIndexes()})]
        if not q:
            return self._warn("写真の組が選択されていません。一覧から、使用しない組を選択してください。")
        self._pair_use(q, False)

    def _pair_all(self):
        if self._aligned():
            self._pair_use(list(self.off), True)

    def _step(self, d):
        self.pick.setCurrentIndex(min(max(self.pick.currentIndex() + d, 0), len(self.photos) - 1))

    def _scene_picked(self, i):
        self.pick.setCurrentIndex(i)
        self._page(0)

    def _draw_ties(self):
        i, uv = self.pick.currentIndex(), None
        if self._aligned() and self.c_tie.isChecked() and self.pair and i in self.pair and self.pair not in self.off:
            uv = self.project.pair_points(self.pair)[2][self.pair.index(i)]
        elif self._aligned() and self.c_tie.isChecked():
            k = [j for j, n in enumerate(self.project.use) if n == i]
            if k:
                b = self.project.free
                uv = norm_to_full(self.photos[i], b.xy[b.cam == k[0]], self.project.ratio)
        self.view.show_ties(uv)

    def _tab_photo(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.b_last = button("前回の作業を再開", self._resume, "light")
        self.b_last.setToolTip("自動で保存された、前回の作業の続きから再開します。")
        self.b_last.setVisible(bool(self._autosaves()))
        v.addWidget(row(self.b_last, None))
        g = QGroupBox("写真の一覧")
        q = QVBoxLayout(g)
        self.t_photo = table(["ファイル名", "画像サイズ (px)", "画像枠サイズ (px)", "画像枠の設定"])
        self.t_photo.setMinimumHeight(220)
        self.t_photo.itemSelectionChanged.connect(self._photo_row)
        q.addWidget(self.t_photo)
        q.addWidget(row(button("写真を追加", self._add), button("選択した写真を除外", self._remove, "light"), None))
        v.addWidget(g, 1)
        g = QGroupBox("カメラの設定")
        f = QFormLayout(g)
        self.focal = dspin(0, 0, 1000, .1, 3, " mm")
        self.focal.setSpecialValueText(" ")                # 0 は未入力。空欄で示す
        self.film_kind = QComboBox()
        for t, x in (("9インチ判（228.6 mm）", 228.6), ("23cm判（230 mm）", 230.0), ("18cm判（180 mm）", 180.0), ("数値で指定", 0)):
            self.film_kind.addItem(t, x)
        self.film = dspin(228.6, 5, 500, .1, 3, " mm")
        self.film.setEnabled(False)
        self.l_cam = sub_label("")
        self.film_kind.currentIndexChanged.connect(self._film)
        for s in (self.focal, self.film):
            s.valueChanged.connect(lambda _: self._invalidate())
        f.addRow("レンズの焦点距離", row(self.focal, Info("focal"), None))
        f.addRow("フィルムの画像サイズ", row(self.film_kind, self.film, Info("film"), None))
        f.addRow(self.l_cam)
        v.addWidget(g)
        g = QGroupBox("画像枠の設定")
        q = QVBoxLayout(g)
        self.frame_note = sub_label("写真を追加すると、黒または白の縁を基に、画像枠が自動で検出されます。右の写真で、枠線が写真の範囲と合っているかを確認してください。")
        q.addWidget(self.frame_note)
        q.addWidget(row(button("画像枠を再検出", self._detect, "light"), button("画像枠を手動で指定", self._frame_pick, "light"),
                        Info("frame"), None))
        v.addWidget(g)
        return w

    def _tab_align(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(sub_label("写真の間で共通する点を見つけ、撮影位置と傾きを計算します。重なりのある写真を対象とします。斜めに撮影された写真は、カメラの向きと位置が記録されている場合にのみ使用されます。"))
        g = QGroupBox("写真合わせの結果")
        q = QVBoxLayout(g)
        self.l_align = QLabel("写真合わせは、まだ実行されていません。")
        self.l_align.setWordWrap(True)
        q.addWidget(self.l_align)
        v.addWidget(g)
        g = QGroupBox("写真合わせに使用する写真の組")
        q = QVBoxLayout(g)
        self.t_pair = table(["使用", "写真の組", "共通点の数", "誤差 (px)"], 1)
        self.t_pair.setMinimumHeight(220)
        self.t_pair.setWordWrap(False)
        self.t_pair.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.t_pair.setStyleSheet("QTableWidget::item:selected { background: #BEDFC2; color: #1e3a2f; }")      # チェックの印が見えるように、淡い色にする
        self.t_pair.horizontalHeader().setSortIndicatorShown(True)
        self.t_pair.horizontalHeader().setSortIndicator(2, Qt.SortOrder.DescendingOrder)
        self.t_pair.itemSelectionChanged.connect(self._pair_row)
        self.t_pair.itemChanged.connect(self._pair_check)
        q.addWidget(self.t_pair, 1)
        q.addWidget(row(button("選択した組を除外", self._pair_drop, "light"), button("全ての組を使用", self._pair_all, "light"), Info("pair"), None))
        self.l_off = QLabel("")
        self.l_off.setWordWrap(True)
        self.l_off.hide()
        q.addWidget(self.l_off)
        v.addWidget(g, 1)
        self.b_align = button("写真合わせを実行", self._align, "primary")
        v.addWidget(self.b_align)
        return w

    def _tab_gcp(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("出力に使用する座標系")
        q = QVBoxLayout(g)
        self.crs = QgsProjectionSelectionWidget()
        self.crs.setCrs(self._default_crs())
        self._crs = self.crs.crs()
        self.crs.crsChanged.connect(self._crs_changed)
        q.addWidget(self.crs)
        v.addWidget(g)
        g = QGroupBox("地図に合わせる方法")
        q = QVBoxLayout(g)
        self.r_none, self.r_gcp = QRadioButton("基準点を使用しない"), QRadioButton("基準点を使用する")
        q.addWidget(row(self.r_none, self.r_gcp, Info("way"), None))
        self.l_nogps = sub_label("「基準点を使用しない」は、位置情報が記録された写真が3枚未満のため、選択できません。")
        q.addWidget(self.l_nogps)
        self.ways = QButtonGroup(self)
        for r in (self.r_none, self.r_gcp):
            self.ways.addButton(r)
            r.toggled.connect(lambda _: self._way())
        v.addWidget(g)
        g = QGroupBox("写真の位置情報による位置合わせ")
        q = QVBoxLayout(g)
        self.geoid = dspin(0, -200, 200, .1, 3, " m")
        self.w_gps = row(QLabel("記録された高さから差し引くジオイド高"), self.geoid, button("自動取得する", self._geoid, "light"), Info("geoid"), None)
        q.addWidget(row(QLabel("写真の位置情報（GNSS）を使用する"), Info("gps"), None))
        q.addWidget(self.w_gps)
        q.addStretch(1)
        self.s_way = QStackedWidget()
        self.s_way.addWidget(g)
        g = QGroupBox("基準点（GCP）による位置合わせ")
        q = QVBoxLayout(g)
        self.b_add = button("基準点（GCP）を追加", self._gcp_add)
        self.b_fix = button("表示中の写真における基準点位置を修正", self._gcp_fix, "light")
        q.addWidget(row(self.b_add, button("写真の一覧から探す", lambda: self._page(GALLERY), "light"), self.b_fix, Info("gcp"), None))
        self.t_gcp = table(["点名", "東 (m)", "北 (m)", "標高 (m)", "登録した写真", "用途", "ΔE", "ΔN", "ΔH"], 4)
        self.t_gcp.verticalHeader().setDefaultSectionSize(32)
        self.t_gcp.setMinimumHeight(200)
        self.t_gcp.itemChanged.connect(self._gcp_edited)
        self.t_gcp.itemSelectionChanged.connect(self._gcp_row)
        q.addWidget(self.t_gcp)
        q.addWidget(row(button("地図上の基準点位置を修正", self._gcp_map, "light"), button("表示中の写真から除外", self._gcp_unset, "light"),
                        button("基準点を削除", self._gcp_del, "light"), Info("role"), None))
        self.sxy = dspin(2, .05, 100, .5, 2, " m")
        self.sz = dspin(2, .05, 100, .5, 2, " m")
        q.addWidget(row(QLabel("基準点の想定誤差　水平"), self.sxy, QLabel("標高"), self.sz, Info("sigma"), None))
        self.c_gps = QCheckBox("写真の位置情報を併用する")
        self.c_gps.setChecked(True)
        q.addWidget(self.c_gps)
        self.s_way.addWidget(g)
        v.addWidget(self.s_way, 1)
        v.addWidget(button("地図に合わせる", self._place, "primary"))
        self.l_fit = QLabel("")
        self.l_fit.setWordWrap(True)
        v.addWidget(self.l_fit)
        self._way_set("gcp")
        return w

    def _way_set(self, k):
        """地図に合わせる方法を選ぶ。gcp: 基準点、gps: 写真の位置情報"""
        (self.r_none if k == "gps" and self.r_none.isEnabled() else self.r_gcp).setChecked(True)

    def _way_get(self):
        return "gcp" if self.r_gcp.isChecked() else "gps"

    def _way(self):
        self.s_way.setCurrentIndex(int(self.r_gcp.isChecked()))
        if self._tab == 2:
            self._stop_pick()

    def _place(self):
        """選んだ方法で、地図に合わせる"""
        {"gcp": self._fit, "gps": self._by_gps}[self._way_get()]()

    def _tab_out(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("出力の設定")
        f = QFormLayout(g)
        self.res_o = dspin(4, .005, 100, .5, 3, " m")
        self.res_d = dspin(10, .01, 500, 1, 3, " m")
        self.size = QComboBox()
        for t, s in (("標準（幅 2400 px）", 2400), ("高精細（幅 4000 px）", 4000), ("最高精細（幅 6000 px）", 6000)):
            self.size.addItem(t, s)
        self.size.currentIndexChanged.connect(lambda _: self._suggest())
        self.l_gsd = sub_label("")
        self.fill = dspin(15, 0, 200, 5, 0, " 画素")
        self.balance = QCheckBox("写真ごとの明るさの違いを補正する")
        self.balance.setChecked(True)
        self.single = QCheckBox("1枚の写真にのみ写っている範囲もオルソ画像に出力する")
        f.addRow("高さの計算に使用する画像サイズ", row(self.size, Info("size"), None))
        f.addRow("オルソ画像の解像度", row(self.res_o, None))
        f.addRow("DSMの解像度", row(self.res_d, None))
        f.addRow("", self.l_gsd)
        f.addRow("欠損値を補間する幅", row(self.fill, Info("fill"), None))
        f.addRow(self.balance)
        f.addRow(self.single)
        self.out = QLineEdit()
        self.out.setPlaceholderText("保存先フォルダを指定してください。")
        self.prefix = QLineEdit("airphoto")
        f.addRow("保存先フォルダ", row(self.out, button("参照", self._browse, "light")))
        f.addRow("ファイル名の接頭辞", self.prefix)
        v.addWidget(g)
        v.addWidget(button("DSMとオルソ画像を作成", self._build, "primary"))
        g = QGroupBox("処理結果の記録")
        q = QVBoxLayout(g)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        q.addWidget(self.log)
        v.addWidget(g, 1)
        return w

    def _tab_slope(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(sub_label("斜面に正対した向きなど、指定した向きから見たオルソ画像を作成します。右ビューワの3Dモデルを回転させて、作成する画像の向きと範囲を決めることもできます。先に「4 DSM・オルソ画像生成」で、DSMを作成してください。"))
        g = QGroupBox("斜面の範囲")
        q = QVBoxLayout(g)
        self.b_box = button("3Dモデルで指定", self._box_pick)
        self.b_box.setCheckable(True)
        self.b_clear = button("範囲の指定を解除", self._range_clear, "light")
        q.addWidget(row(button("地図で指定", self._slope_pick), self.b_box, self.b_clear, Info("slope"), None))
        self.l_slope = QLabel("")
        self.l_slope.setWordWrap(True)
        q.addWidget(self.l_slope)
        v.addWidget(g)
        g = QGroupBox("投影の設定")
        f = QFormLayout(g)
        self.auto_angle = QComboBox()
        for t, k in (("DSMから自動で決定", True), ("角度を数値で指定", False), ("3Dモデルの表示と同じ向き", "view")):
            self.auto_angle.addItem(t, k)
        self.angle = dspin(45, 0, 90, 5, 1, " °")
        self.auto_angle.currentIndexChanged.connect(lambda _: self._range_text())
        self.res_s = dspin(.05, .005, 100, .01, 3, " m")
        self.dsm = QLineEdit()
        self.dsm.setPlaceholderText("DSMのファイルを指定してください。")
        self.dsm.editingFinished.connect(self._model_load)
        self.slope_name = QLineEdit("slope1")
        f.addRow("投影する向き", row(self.auto_angle, self.angle, Info("angle"), None))
        f.addRow("斜め画像の解像度", row(self.res_s, None))
        f.addRow("使用するDSM", row(self.dsm, button("参照", self._slope_dsm, "light")))
        f.addRow("画像の名称", self.slope_name)
        v.addWidget(g)
        self.l_range = QLabel("")
        self.l_range.setWordWrap(True)
        v.addWidget(self.l_range)
        v.addWidget(button("斜め画像を作成", self._slope_build, "primary"))
        self.l_out = QLabel("")
        self.l_out.setWordWrap(True)
        self.l_out.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.l_out)
        v.addStretch(1)
        return w

    # ================================================================ 共通
    def _warn(self, text, detail=""):
        m = QMessageBox(QMessageBox.Icon.Warning, self.windowTitle(), text, parent=self)
        if detail:
            m.setDetailedText(detail)
        m.exec()

    def _ask(self, text):
        return QMessageBox.question(self, self.windowTitle(), text) == QMessageBox.StandardButton.Yes

    def _run(self, fn, done):
        if self.worker is not None:
            return
        self._stop_pick()
        self.worker = Worker(fn, self)
        self.tabs.setEnabled(False)
        self.b_stop.setEnabled(True)
        self.worker.progress.connect(self._on_progress)

        def finish():
            if self.worker is not None:
                self.worker.wait()
                self.worker.deleteLater()
            self.worker = None
            self.tabs.setEnabled(True)
            self.model.loading = False
            self.b_stop.setEnabled(False)

        def ok(r):
            finish()
            self.bar.setValue(100)
            done(r)

        def ng(text, detail):
            finish()
            self.bar.setValue(0)
            self.msg.setText("処理を中止しました。" if not text else "")
            if text:
                self._warn(text, detail)
        self.worker.succeeded.connect(ok)
        self.worker.failed.connect(ng)
        self.worker.start()

    def _on_progress(self, p, m):
        self.bar.setValue(p)
        if m:
            self.msg.setText(m)

    def _cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.msg.setText("中止しています。実行中の計算が終わるまで、しばらくお待ちください。")

    def _aligned(self):
        return self.project is not None and self.project.free is not None

    def _refresh(self):
        """一覧と写真の選択肢を作り直す"""
        self._busy = True
        self.t_photo.setRowCount(len(self.photos))
        for i, p in enumerate(self.photos):
            a, b, c, d = p.frame
            whole = (a, b, c, d) == (0, 0, p.width, p.height)
            for k, t in enumerate((p.name, f"{p.width}×{p.height}", f"{c - a:.0f}×{d - b:.0f}",
                                   "デジタル写真" if p.digital else "自動検出" if p.auto else "未検出（画像全体）" if whole else "手動指定")):
                it = cell(t)
                if k == 3 and not p.auto and not p.digital:
                    it.setForeground(QColor("#C0392B") if whole else ORANGE.darker())
                self.t_photo.setItem(i, k, it)
        cur = self.pick.currentIndex()
        self.pick.clear()
        self.pick.addItems([p.name for p in self.photos])
        self._busy = False
        if self.photos:
            self.pick.setCurrentIndex(min(max(cur, 0), len(self.photos) - 1))
        dig = bool(self.photos) and all(p.digital for p in self.photos)
        self.focal.setEnabled(not dig)
        self.film_kind.setEnabled(not dig)
        self.film.setEnabled(not dig and not self.film_kind.currentData())
        self.l_cam.setVisible(dig)
        if dig:
            m = [p.meta for p in self.photos]
            n = sum("lon" in q for q in m)
            t = "デジタルカメラで撮影された写真です。焦点距離は、写真に記録された情報から自動で設定されます。"
            t += "レンズの歪みは、" + ("メーカーの検定値を基に調整します。" if all("lens" in q for q in m) else "写真の重なりから推定します。")
            t += f"<br>位置情報のある写真：{n} / {len(m)} 枚" + (f"（うちRTK {sum(bool(q.get('rtk')) for q in m)} 枚）" if n else "")
            k = sum(q.get("pitch", -90) > -75 for q in m)
            if k:
                t += f"<br>斜めに撮影された写真が {k} 枚あります。"
                t += ("写真合わせでは、写真に記録されたカメラの向きと位置も使用します。" if all("pose" in q and q.get("alt") is not None for q in m)
                      else "カメラの向きまたは位置が記録されていない写真があるため、真下を撮影した写真とつながらない場合があります。")
            k = [p for p in self.photos if p.extra]
            if k:
                t += f"<br><b>{'温度のバンド' if k[0].celsius else '4番目以降のバンド'}を含む写真：{len(k)} / {len(m)} 枚</b><br>このバンドの値は、明るさの補正や写真同士の合成を行わずに、オルソ画像と斜め画像の4番目のバンドに出力します。"
                if len(k) < len(m):
                    t += "なお、このバンドを含まない写真だけに写っている範囲は、値なし（0）になります。"
            self.l_cam.setText(t)
        gps = sum("lon" in p.meta and p.meta.get("alt") is not None for p in self.photos) >= 3
        self.r_none.setEnabled(gps or not self.photos)
        self.l_nogps.setVisible(not gps and bool(self.photos))
        if not self.r_none.isEnabled():
            self.r_gcp.setChecked(True)
        self.c_gps.setVisible(gps)
        self._way()
        self.album.set_photos(self.photos)
        s = sorted(p.size for p in self.photos)
        bad = [p.name for p in self.photos if s and abs(p.size / s[len(s) // 2] - 1) > .01]
        self.frame_note.setText(
            "画像枠の大きさが、ほかの写真と1%以上異なるものがあります。枠線の位置を確認してください：" + "、".join(bad) if bad else
            "写真を追加すると、黒または白の縁を基に、画像枠が自動で検出されます。右の写真で、枠線が写真の範囲と合っているかを確認してください。")
        self._show_photo()
        self._gcp_table()

    def _show_photo(self, _=None):
        if self._busy:
            return
        i = self.pick.currentIndex()
        try:
            self.view.show_photo(self.photos[i] if 0 <= i < len(self.photos) else None)
        except (SfmError, RuntimeError) as e:
            return self._warn(str(e))
        self.view.show_frame()
        n = len(self.photos)
        self.b_prev.setEnabled(i > 0)
        self.b_next.setEnabled(0 <= i < n - 1)
        self.l_no.setText(f"{i + 1} / {n}" if n else "")
        self.scene.set_current(i)
        self.album.set_current(i)
        self.c_tie.setVisible(self._aligned())
        self._draw_ties()
        self._draw_marks()

    def _draw_marks(self):
        i, m = self.pick.currentIndex(), []
        for g in self.gcps + ([self.new] if self.new else []):
            if i in g.obs:
                s = self.score.get((id(g), i), 1)
                m.append((g.name, *g.obs[i], GREEN if s >= SURE else ORANGE))
        if self.mode and self.mode[0] == "frame" and self.mode[1]:
            m.append(("左上", *self.mode[1], RED))
        self.view.show_marks(m)

    def _invalidate(self, ask=False):
        """写真やカメラの条件が変わったので、計算結果を無効にする"""
        self.project, self.placed, self.resid = None, None, {}
        self.l_align.setText("写真合わせは、まだ実行されていません。")
        self.off, self.pair = set(), None
        self._busy, b = True, self._busy
        self.t_pair.setRowCount(0)
        self._busy = b
        self.l_off.hide()
        self.b_unpair.hide()
        self.b_focus.hide()
        self.l_fit.setText("")
        self.scene.set_data(None)
        self.c_tie.setVisible(False)
        self.view.show_ties(None)

    def _stop_pick(self):
        self.mode, self.new, self._ph = None, None, ""
        self.view.set_pick(False)
        self._hint_default()
        self._drop_bar()
        if self.canvas.mapTool() is self.tool:
            self.canvas.unsetMapTool(self.tool)
        self._draw_marks()

    # ================================================================ 1 写真
    def _add(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "写真を選択", "", IMAGES)
        if fs:
            self.add_photos(fs)

    def add_photos(self, files):
        have = {os.path.normcase(os.path.abspath(p.path)) for p in self.photos}
        files = [f for f in files if os.path.normcase(os.path.abspath(f)) not in have]
        # 可視光と温度が別のファイルの場合、温度は可視光の写真と一緒に読み込む
        files = [f for f in files if not (f.lower().endswith("_lwir.tif") and os.path.isfile(f[:-9] + "_RGB.jpg"))]
        if not files:
            return

        def work(progress):
            out = []
            for i, f in enumerate(sorted(files)):
                progress(100 * i / len(files), "画像枠を検出しています：" + os.path.basename(f))
                p = Photo(f)
                p.detect_frame()
                out.append(p)
            return out

        def done(r):
            self.photos += r
            fixed = fix_frames(self.photos)
            self._invalidate()
            self._crs_from_photos()
            if not self.gcps:
                self._way_set("gps" if sum("lon" in p.meta and p.meta.get("alt") is not None for p in self.photos) >= 3 else "gcp")
            self.msg.setText(f"{len(r)} 枚の写真を追加しました。" + ("次の写真は、ほかの写真の画像枠の大きさを基に、検出結果を補正しました：" + "、".join(fixed) if fixed else ""))
            self._refresh()
        self._run(work, done)

    def _crs_from_photos(self):
        """プロジェクトの座標系が使えないときは、写真の位置に合ったUTM座標系を選ぶ"""
        q = [p.meta["lon"] for p in self.photos if "lon" in p.meta]
        if q and not self.gcps and not self._metric(QgsProject.instance().crs()):
            zone = int((sorted(q)[len(q) // 2] + 180) // 6) + 1
            if 51 <= zone <= 55:
                self.crs.setCrs(QgsCoordinateReferenceSystem(f"EPSG:{6688 + zone - 51}"))

    def _remove(self):
        rows = sorted({i.row() for i in self.t_photo.selectedIndexes()}, reverse=True)
        if not rows:
            return
        if self.gcps and not self._ask("写真を除外すると、写真合わせをもう一度実行する必要があります。なお、基準点の地図上の位置は保持されます。\n写真を除外しますか？"):
            return
        keep = [i for i in range(len(self.photos)) if i not in rows]
        new = {o: n for n, o in enumerate(keep)}
        for g in self.gcps:
            g.obs = {new[i]: v for i, v in g.obs.items() if i in new}
        self.score = {}
        self.photos = [self.photos[i] for i in keep]
        self._invalidate()
        self._refresh()

    def _photo_row(self):
        r = self.t_photo.currentRow()
        if not self._busy and r >= 0:
            self.pick.setCurrentIndex(r)

    def _film(self, _=None):
        x = self.film_kind.currentData()
        self.film.setEnabled(not x)
        if x:
            self.film.setValue(x)

    def _detect(self):
        if self.photos:
            p = self.photos[self.pick.currentIndex()]
            ok = p.detect_frame()
            fix_frames(self.photos)
            if not ok:
                self._warn("写真の縁を検出できなかったため、画像全体を画像枠に設定しました。\n縁のある画像の場合は、「画像枠を手動で指定」を押し、左上と右下の角をクリックしてください。")
            self._invalidate()
            self._refresh()

    def _frame_pick(self):
        if self.photos and self.photos[self.pick.currentIndex()].digital:
            return self._warn("デジタルカメラの写真では、画像全体を計算に使用します。このため、画像枠を指定する必要はありません。")
        if self.photos:
            self._stop_pick()
            self.mode = ["frame", None]
            self.view.set_pick(True)
            self._page(0)
            self._hint_pick("<b>画像枠の左上の角</b>をクリックしてください。写真を拡大すると、より正確に指定できます。")

    # ================================================================ 2 写真合わせ
    def _align(self):
        if self.photos and not all(p.digital for p in self.photos) and self.focal.value() <= 0:
            return self._warn("レンズの焦点距離が入力されていません。スキャンした写真では、焦点距離が計算に必要です。「1 写真取込」の「レンズの焦点距離」に、写真の余白や撮影記録に記載された値を入力してください。")
        whole = [p.name for p in self.photos if not p.auto and p.frame == (0.0, 0.0, float(p.width), float(p.height))]
        if whole and not self._ask("画像枠を検出できず、画像全体を画像枠としている写真があります。\n" + "、".join(whole[:8])
                                   + "\n\n縁のないデジタル画像の場合は、このまま正しく計算できます。縁のあるスキャン画像の場合は、「いいえ」を選択し、画像枠を手動で指定してください。\n\nこのまま続けますか？"):
            return
        old, off = self.project if self._aligned() else None, set(self.off)
        if old is None:
            self._invalidate()
        try:
            pr = pl.Project(list(self.photos), self.focal.value(), self.film.value())
        except SfmError as e:
            return self._warn(str(e))
        if old is not None and old.match:                  # 同じ写真なので、照合の結果をそのまま使い、使う組だけを変えて計算する
            pr.take(old, off)
        pr.off = off

        def work(progress):
            pr.align(sub(progress, 0, 95))
            return SceneData(pr, sub(progress, 95, 100))

        def done(scene):
            again = self.placed is not None
            self._invalidate()
            self.project, self.off = pr, set(pr.off)
            if again:
                self.l_fit.setText("写真合わせを再度実行したため、地図に合わせた結果は無効になりました。もう一度、「地図に合わせる」を押してください。")
            self._show_align(scene)
            self._gcp_table()
            self._page(1)
            self.msg.setText("写真合わせが完了しました。撮影位置と共通点を、右の画面で確認できます。" + self._autosave())
        self._run(work, done)

    def _show_align(self, scene):
        self.scene.set_data(scene)
        self._show_photo()
        s = self.project.stats
        t = [f"<b>{len(self.project.use)} / {len(self.photos)} 枚</b>の撮影位置が求められました。共通点は {s['points']:,} 点、"
             f"再投影誤差の中央値は {s['reproj']:.2f} px です（画像枠の幅を {s['size']} px とした場合の値）。"]
        if s["reproj"] > 1:
            t.append("<span style='color:#C0392B'>再投影誤差が大きくなっています。画像枠の位置と焦点距離を確認してください。</span>")
        if s["dropped"]:
            t.append("<span style='color:#C0392B'>ほかの写真とつながらなかった写真：" + "、".join(s["dropped"]) + "</span>")
        if s["weak"]:
            t.append("<span style='color:#C0392B'>共通点が少なく、位置が不安定な可能性のある写真：" + "、".join(s["weak"]) + "</span>")
        t.append("続けて、「3 地図合わせ」に進んでください。")
        self.l_align.setText("<br>".join(t))
        self._busy = True
        q, t = s["pairs"], self.t_pair
        t.setSortingEnabled(False)
        t.setRowCount(len(q))
        for r, (i, j, n, *e) in enumerate(q):
            e = e[0] if e else self.project._pair_error((i, j))
            a = item("", int((i, j) not in self.off))
            a.setFlags(a.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            a.setCheckState(Qt.CheckState.Unchecked if (i, j) in self.off else Qt.CheckState.Checked)
            b = item(f"{self.photos[i].name} – {self.photos[j].name}", i * 10000 + j)
            b.setData(Qt.ItemDataRole.UserRole, [i, j])
            c = item("—" if e is None else "10以上" if e >= 10 else f"{e:.2f}", -1.0 if e is None else e, True)
            if e is not None and e > LIMIT:
                c.setForeground(QColor("#C0392B"))
            for k, x in enumerate((a, b, item(f"{n:,}", n, True), c)):
                t.setItem(r, k, x)
        t.setSortingEnabled(True)
        self._busy = False
        self.scene.set_alive(self.project.alive(self.off) if self.off else None)
        self._pair_show()
        self._off_note()

    # ================================================================ 3 地図合わせ
    def _default_crs(self):
        c = QgsProject.instance().crs()
        if self._metric(c):
            return c
        p = self._to(self.canvas.center(), c, QgsCoordinateReferenceSystem("EPSG:4326"))
        zone = min(max(int((p.x() + 180) // 6) + 1, 51), 55) if p and 120 < p.x() < 156 else 53
        return QgsCoordinateReferenceSystem(f"EPSG:{6688 + zone - 51}")       # JGD2011 / UTM

    @staticmethod
    def _metric(c):
        return c.isValid() and not c.isGeographic() and c.authid() != "EPSG:3857" \
            and c.mapUnits() == QgsUnitTypes.DistanceUnit.DistanceMeters

    @staticmethod
    def _to(p, a, b):
        try:
            return QgsCoordinateTransform(a, b, QgsProject.instance()).transform(QgsPointXY(p))
        except QgsCsException:
            return None

    def _crs_changed(self, c):
        if not self._metric(c):
            self._warn("選択した座標系は使用できません。平面直角座標系やUTM座標系など、メートル単位の投影座標系を選択してください。\n"
                       "なお、Webメルカトル（EPSG:3857）は、地図上の距離が実際の距離と異なるため使用できません。")
            self.crs.blockSignals(True)
            self.crs.setCrs(self._crs)
            self.crs.blockSignals(False)
            return
        for g in self.gcps:
            p = self._to(QgsPointXY(g.e, g.n), self._crs, c)
            if p:
                g.e, g.n = p.x(), p.y()
        self._crs = c
        self._slope_set([])
        self._set_frame(None)
        self._unplace()
        self._gcp_table()

    def _unplace(self):
        """基準点が変わったので、地図合わせの結果を無効にする"""
        self.resid = {}
        if self.placed:
            self.placed = None
            self.l_fit.setText("基準点または座標系が変更されました。もう一度、地図合わせ処理を実行してください。")

    def _gcp_table(self):
        self._busy = True
        cur = self.t_gcp.currentRow()
        self.t_gcp.setRowCount(0)                   # 前の選択欄が残って重ならないように作り直す
        self.t_gcp.setRowCount(len(self.gcps))
        for r, g in enumerate(self.gcps):
            self.t_gcp.setItem(r, 0, cell(g.name, True))
            for k, v in ((1, g.e), (2, g.n), (3, g.h)):
                self.t_gcp.setItem(r, k, cell("" if v is None else f"{v:.{self._digits()}f}", True, True))
            weak = any(self.score.get((id(g), i), 1) < SURE for i in g.obs)
            it = cell(f"{len(g.obs)}枚" + ("（要確認）" if weak else ""))
            if weak or len(g.obs) < 2:
                it.setForeground(QColor("#C0392B"))
            self.t_gcp.setItem(r, 4, it)
            c = QComboBox()
            c.setStyleSheet("QComboBox { padding: 0 4px; border: none; }")
            for v, t in ROLES:
                c.addItem(t, v)
            c.setCurrentIndex(c.findData(g.role))
            c.currentIndexChanged.connect(lambda _, g=g, c=c: self._role(g, c.currentData()))
            self.t_gcp.setCellWidget(r, 5, c)
            q = self.resid.get(g.name)
            for k, n in ((6, "de"), (7, "dn"), (8, "dh")):
                it = cell(f"{q[n]:+.{self._digits()}f}" if q else "", right=True)
                if q and abs(q[n]) > 3 * (self.sz if k == 8 else self.sxy).value():
                    it.setForeground(QColor("#C0392B"))
                self.t_gcp.setItem(r, k, it)
        if 0 <= cur < len(self.gcps):
            self.t_gcp.selectRow(cur)
        self._busy = False
        self._map_marks()
        self._draw_marks()
        self._album_marks()

    def _role(self, g, v):
        g.role = v
        self._unplace()
        self._gcp_table()

    def _gcp_edited(self, it):
        if self._busy:
            return
        g, k = self.gcps[it.row()], it.column()
        if k == 0:
            t = it.text().strip()
            if t and all(t != q.name for q in self.gcps if q is not g):
                self.resid.pop(g.name, None)
                g.name = t
        elif k in (1, 2, 3):
            try:
                v = float(it.text().replace(",", ""))
                if math.isfinite(v):
                    setattr(g, "enh"[k - 1], v)
                    self._unplace()
            except ValueError:
                pass
        self._gcp_table()

    def _gcp_row(self):
        """選んだ点が写る写真を開いて、その場所を表示する"""
        r = self.t_gcp.currentRow()
        if self._busy or not 0 <= r < len(self.gcps):
            return
        g = self.gcps[r]
        self._album_marks()
        if g.obs:
            if self.pick.currentIndex() not in g.obs:
                self.pick.setCurrentIndex(sorted(g.obs)[0])
            if self.stack.currentIndex() == GALLERY:
                return
            self._page(0)
            z = max(self.view.transform().m11(), .7)
            self.view.center_on(*g.obs[self.pick.currentIndex()], z)

    def _selected(self):
        r = self.t_gcp.currentRow()
        if not 0 <= r < len(self.gcps):
            self._warn("基準点が選択されていません。左の基準点の一覧から、対象の基準点を選択してください。")
            return None
        return self.gcps[r]

    def _gcp_add(self):
        if not self._aligned():
            return self._warn("写真合わせの結果がありません。先に「2 写真合わせ」を実行してください。")
        self._stop_pick()
        self.mode = ["photo"]
        self.view.set_pick(True)
        if self.stack.currentIndex() != GALLERY:
            self._page(0)
        self._hint_pick("<b>右の写真</b>で、現在の地図でも識別できる地点をクリックしてください。別の写真で指定する場合は、「写真の一覧」から写真を選択できます。")

    def _gcp_fix(self):
        g = self._selected()
        if g:
            self._stop_pick()
            self.mode = ["fix", g]
            self.view.set_pick(True)
            self._page(0)
            self._hint_pick(f"<b>{g.name}</b> の正しい位置をクリックしてください。写真を切り替えると、ほかの写真での位置も続けて修正できます。タブを切り替えると、修正を終了します。")

    def _gcp_map(self):
        g = self._selected()
        if g:
            self._stop_pick()
            self._start_map(g)

    def _start_map(self, g):
        """プラグインの画面をいったん隠し、QGISの地図でクリックを待つ"""
        self.mode = ["map", g]
        self.view.set_pick(False)
        self.hint.setText(f"続けて、<b>QGISキャンバス</b>で {g.name} と同じ地点をクリックしてください。")
        self._ask_map(f"{g.name} と同じ地点をクリックしてください。")

    def _ask_map(self, text):
        self._drop_bar()
        bar = self.iface.messageBar()
        m = bar.createMessage("", text)                    # 幅が狭くても全文が見えるように、題名は付けない
        m.setToolTip("ホイールで拡大・縮小、スペースキーを押しながらマウスを動かすと移動できます。")
        for t, f in (("基準点位置の指定を再開", self._arm_map), ("中止してプラグイン画面に戻る", self._back)):
            b = QPushButton(t)
            b.clicked.connect(lambda _=False, f=f: f())
            m.layout().addWidget(b)
        self.bar_item = bar.pushWidget(m, Qgis.MessageLevel.Info)
        self._away = True
        self.hide()
        w = self.iface.mainWindow()
        w.raise_()
        w.activateWindow()
        self._arm_map()

    def _arm_map(self):
        """地図の移動など別の道具に替えた後でも、クリックの待ち受けに戻せるようにする"""
        if self.mode and self.mode[0] in ("map", "slope"):
            self.canvas.setMapTool(self.tool)
            self.canvas.setFocus()

    def _drop_bar(self):
        m, self.bar_item = self.bar_item, None
        if m is not None:
            try:
                self.iface.messageBar().popWidget(m)
            except RuntimeError:                 # 利用者がすでに閉じている
                pass

    def _back(self):
        self._stop_pick()
        self._return()

    def _return(self):
        self._away = False
        self.show()
        self.raise_()
        self.activateWindow()

    def _gcp_unset(self):
        g = self._selected()
        if g and g.obs.pop(self.pick.currentIndex(), None):
            self._unplace()
            self._gcp_table()

    def _gcp_del(self):
        g = self._selected()
        if g:
            self.gcps.remove(g)
            self._unplace()
            self._gcp_table()

    def _photo_clicked(self, x, y):
        if not self.mode:
            return
        i, kind = self.pick.currentIndex(), self.mode[0]
        if kind == "frame":
            if self.mode[1] is None:
                self.mode[1] = (x, y)
                self._hint_pick("続けて、<b>画像枠の右下の角</b>をクリックしてください。")
                return self._draw_marks()
            a, b = self.mode[1]
            if x - a < 100 or y - b < 100:
                return self._warn("右下の角として指定した位置が正しくありません。左上の角より右下にある位置をクリックしてください。")
            p = self.photos[i]
            p.frame, p.auto = (a, b, x, y), False
            self._stop_pick()
            self._invalidate()
            self._refresh()
        elif kind == "photo":
            try:
                hit = self.project.transfer(i, (x, y))
            except SfmError as e:
                return self._warn(str(e))
            n = 1
            while any(g.name == f"G{n}" for g in self.gcps):
                n += 1
            g = pl.Gcp(f"G{n}", None, None, None)
            for q, (uv, s) in hit.items():
                if s >= MAYBE:
                    g.obs[q] = uv
                    self.score[id(g), q] = s
            self.new = g
            self._draw_marks()
            if len(g.obs) < 2 and not self._ask("ほかの写真では、同じ地点を自動で検出できませんでした。このまま登録する場合は、登録後に「表示中の写真における基準点位置を修正」を使用して、もう1枚以上の写真で位置を指定する必要があります。\n\n"
                                               "このまま、地図上の位置を指定しますか？\n「いいえ」を選択すると、別の地点を選び直せます。"):
                self.new = None
                return self._draw_marks()
            self._start_map(g)
        elif kind == "fix":
            g = self.mode[1]
            g.obs[i] = (x, y)
            self.score[id(g), i] = 1.0
            self._unplace()
            self._gcp_table()

    def _map_clicked(self, p, _button):
        if self.mode and self.mode[0] == "slope":
            return self._slope_clicked(p)
        if not self.mode or self.mode[0] != "map":
            return
        g, src = self.mode[1], self.canvas.mapSettings().destinationCrs()
        q = self._to(p, src, self._crs)
        ll = self._to(p, src, QgsCoordinateReferenceSystem("EPSG:4326"))
        if q is None or ll is None:
            self._back()
            return self._warn("クリックした地点の座標を、選択した座標系に変換できません。「出力に使用する座標系」が、対象地域に合っているかを確認してください。")
        note = ""
        try:
            h, name = gsidem.elevation(ll.x(), ll.y())
            note = f"標高は {h:.1f} m（{name}）です。" if h is not None else ""
        except OSError:
            h = None
        g.e, g.n, g.h = q.x(), q.y(), h
        if g is self.new:
            self.gcps.append(g)
        self._unplace()
        self._stop_pick()
        self._gcp_table()
        self._busy = True
        self.t_gcp.selectRow(self.gcps.index(g))
        self._busy = False
        self.hint.setText(f"{g.name} を登録しました。{note}" if note else
                          f"<span style='color:#C0392B'>{g.name} の標高を取得できませんでした。一覧の「標高 (m)」の欄に、標高を直接入力してください。</span>")
        self._return()

    def _map_marks(self):
        for m in self.marks:
            self.canvas.scene().removeItem(m)
        self.marks = []
        if not self.isVisible() and not self._away:
            return
        for g in self.gcps:
            if g.e is None:
                continue
            p = self._to(QgsPointXY(g.e, g.n), self._crs, self.canvas.mapSettings().destinationCrs())
            if p:
                m = QgsVertexMarker(self.canvas)
                m.setCenter(p)
                m.setIconType(QgsVertexMarker.IconType.ICON_CROSS)
                m.setColor(RED if g.role == "control" else ORANGE)
                m.setIconSize(14)
                m.setPenWidth(3)
                m.setToolTip(g.name)
                self.marks.append(m)

    def _fit(self):
        if not self._aligned():
            return self._warn("写真合わせの結果がありません。先に「2 写真合わせ」を実行してください。")
        no = [g.name for g in self.gcps if g.role != "off" and g.h is None]
        if no:
            return self._warn("標高が入力されていない基準点があります。一覧の「標高 (m)」の欄に入力してください：" + "、".join(no))
        pr, a = self.project, (list(self.gcps), self.sxy.value(), self.sz.value(), True, self._crs.toWkt(GDAL_WKT),
                               not self.c_gps.isHidden() and self.c_gps.isChecked())

        def work(progress):
            progress(10, "基準点を使用して、地図に合わせています")
            return pr.by_gcp(*a)

        def done(r):
            self.placed = "gcp"
            self.resid = {q["name"]: q for q in r}
            self._show_fit(r)
            self._gcp_table()
            self._suggest(True)
            self.msg.setText("地図合わせ処理が完了しました。" + self._autosave())
        self._run(work, done)

    def _rms(self, r, role):
        q = [x for x in r if x["role"] == role]
        if not q:
            return None
        f = lambda *k: math.sqrt(sum(x[n] ** 2 for x in q for n in k) / len(q))
        return len(q), f("de", "dn"), f("dh")

    def _gsd_text(self):
        return f"地上画素寸法は {self.project.gsd():.3g} m です。続けて、「4 DSM・オルソ画像生成」に進んでください。"

    def _digits(self):
        """残差を表示する小数の桁数。cm精度の基準点では細かく出す。"""
        return 1 if min(self.sxy.value(), self.sz.value()) >= .5 else 3

    def _show_fit(self, r):
        t, d = [], self._digits()
        for role, name in (("control", "計算に使用した基準点"), ("check", "検証に使用した基準点")):
            s = self._rms(r, role)
            if s:
                t.append(f"{name} {s[0]}点：残差（RMS）は、水平 {s[1]:.{d}f} m、標高 {s[2]:.{d}f} m です。")
        c = self.project.stats.get("calibrated")
        if c:
            t.append(f"焦点距離を {c[0] * 100:+.3f}%補正し、レンズの歪みも調整しました。")
        else:
            t.append("計算に使用する基準点を6点以上登録すると、焦点距離とレンズの歪みも調整されます。")
        t.append(self._gsd_text())
        self.fit_text = t
        self.l_fit.setText("<br>".join(t))

    def _geoid(self):
        q = [(p.meta["lon"], p.meta["lat"]) for p in self.photos if "lon" in p.meta]
        try:
            n = gsidem.geoid(sum(a for a, _ in q) / len(q), sum(b for _, b in q) / len(q))
        except OSError as e:
            return self._warn(f"国土地理院のサイトから、ジオイド高を取得できませんでした。インターネットへの接続を確認し、再度実行するか、値を直接入力してください。\n{e}")
        self.geoid.setValue(n)
        self.msg.setText(f"国土地理院のサイトから取得したジオイド高 {n:.3f} m（ジオイド2024）を入力しました。")

    def _by_gps(self):
        if not self._aligned():
            return self._warn("写真合わせの結果がありません。先に「2 写真合わせ」を実行してください。")
        pr, a = self.project, (self._crs.toWkt(GDAL_WKT), self.geoid.value())

        def work(progress):
            progress(10, "写真の位置情報を使用して、地図に合わせています")
            return pr.by_gps(*a)

        def done(r):
            self.placed, self.resid = "gps", {}
            f = [math.sqrt(sum(x[k] ** 2 for x in r) / len(r)) for k in ("de", "dn", "dh")]
            t = [f"写真 {len(r)}枚の位置情報を使用して、地図に合わせました。記録された位置との差（RMS）は、水平 {math.hypot(*f[:2]):.3f} m、高さ {f[2]:.3f} m です。",
                 f"高さは、記録された値から {a[1]:.3f} m を差し引いた値です。" if a[1] else "高さは、写真に記録された値のままです。楕円体高で記録されている場合は、標高と30〜40 m程度異なります。"]
            d = self._dem_check()
            if d is not None:
                t.append(f"国土地理院の標高タイルとの差は、中央値で {d:+.1f} m です。"
                         + ("<br><span style='color:#C0392B'>標高との差が大きくなっています。写真の高さが楕円体高で記録されていないか、差し引くジオイド高が正しいかを確認してください。</span>" if abs(d) > 15 else ""))
            t.append(self._gsd_text())
            self.fit_text = t
            self.l_fit.setText("<br>".join(t))
            self._gcp_table()
            self._suggest(True)
            self.msg.setText("地図合わせ処理が完了しました。" + self._autosave())
        self._run(work, done)

    def _dem_check(self, n=7):
        """求めた地上の点と国土地理院の標高との差(中央値)。通信できなければ None"""
        b, d = self.project.block, []
        k = b.X[:, :2] - b.X[:, :2].mean(0)
        for i in (k ** 2).sum(1).argsort()[:: max(len(k) // (n * 2), 1)][:n]:
            p = self._to(QgsPointXY(b.X[i, 0] * self.project.scale + self.project.origin[0],
                                    b.X[i, 1] * self.project.scale + self.project.origin[1]),
                         self._crs, QgsCoordinateReferenceSystem("EPSG:4326"))
            try:
                h = gsidem.elevation(p.x(), p.y())[0] if p else None
            except OSError:
                return None
            if h is not None:
                d.append(float(b.X[i, 2]) - h)
        return sorted(d)[len(d) // 2] if len(d) >= 3 else None

    # ================================================================ 4 出力
    def _suggest(self, both=False):
        if not (self.project and self.placed):
            return
        full = self.project.gsd()
        s = sorted(p.size for p in self.photos)[len(self.photos) // 2]
        work = full * max(1, s / self.size.currentData())
        if both:
            self.res_o.setValue(max(nice(full), .005))
            self.res_s.setValue(self.res_o.value())
        self.res_d.setValue(max(nice(work * 2.2), .02))
        self._gsd_note(full)

    def _gsd_note(self, full):
        s = sorted(p.size for p in self.photos)[len(self.photos) // 2]
        work = full * max(1, s / self.size.currentData())
        self.l_gsd.setText(f"元の画像の地上画素寸法は約 {full:.3g} m、高さの計算に使用する画像の地上画素寸法は約 {work:.3g} m です。"
                           "DSMの解像度は、後者の2〜3倍を目安に設定してください。")

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "保存先フォルダ", self.out.text())
        if d:
            self.out.setText(d)

    @staticmethod
    def _extra_text(x):
        """4番目のバンド(温度など)が、元の値のまま出力されているかの記録"""
        if not x:
            return []
        k, c = x["celsius"] or (1, 0), "℃" if x["celsius"] else ""
        s = lambda q: f"{q[0] * k[0] + k[1]:.4g}〜{q[1] * k[0] + k[1]:.4g} {c}".strip() if q and np.isfinite(q[0]) else "なし"     # noqa: E731
        ok = not x["out"] or (x["out"][0] >= x["source"][0] - .51 and x["out"][1] <= x["source"][1] + .51)
        return [f"{'温度のバンド' if c else '4番目のバンド'}：写真 {x['count']} 枚の値を出力しました。元の写真の値の範囲は {s(x['source'])}、出力した画像の値の範囲は {s(x['out'])}、"
                f"値のある画素の割合は {x['share'] * 100:.1f}% です。" + ("" if ok else "出力した値が元の写真の範囲を超えているため、値を確認してください。")]

    def _overwrite(self, paths):
        """同じ名前のファイルがあれば確認し、QGISで開いているレイヤを閉じる。続けてよければ True"""
        have = [p for p in paths if os.path.exists(p)]
        if have:
            if not self._ask("保存先に同じ名前のファイルがあります。続けると、次のファイルが上書きされます。\n\n" + "\n".join(os.path.basename(p) for p in have)
                             + "\n\n上書きしますか？"):
                return False
            src = {os.path.normcase(os.path.abspath(p)) for p in have}
            for lay in list(QgsProject.instance().mapLayers().values()):
                if os.path.normcase(os.path.abspath(lay.source())) in src:
                    QgsProject.instance().removeMapLayer(lay.id())
        return True

    def _build(self):
        if not self.placed:
            return self._warn("地図合わせ処理が完了していません。先に「3 地図合わせ」を実行してください。")
        d, n = self.out.text().strip(), self.prefix.text().strip() or "airphoto"
        if not os.path.isdir(d):
            return self._warn("保存先フォルダが指定されていないか、見つかりません。「参照」を押して、保存先フォルダを選択してください。")
        if any(c in n for c in '\\/:*?"<>|'):
            return self._warn('ファイル名の接頭辞に、使用できない文字が含まれています。次の文字を除いてください：\\ / : * ? " < > |')
        base = os.path.join(d, n)
        path = dict(dsm=base + "_dsm.tif", ortho=base + "_ortho.tif", cams=base + "_cameras.csv", report=base + "_report.txt")
        if not self._overwrite(path.values()):
            return
        pr = self.project
        o = dict(wkt=self._crs.toWkt(GDAL_WKT), dsm_res=self.res_d.value(),
                 ortho_res=self.res_o.value(), size=self.size.currentData(), fill=self.fill.value(),
                 single=self.single.isChecked(), balance=self.balance.isChecked(),
                 vertical="height above sea level, same as GCP heights (GSI DEM: T.P.)" if self.placed == "gcp"
                 else f"height recorded in photos minus {self.geoid.value():.3f} m")

        def work(progress):
            try:
                return pr.build(path["dsm"], path["ortho"], progress=progress, **o)
            except (RuntimeError, PermissionError) as e:
                raise SfmError("ファイルを書き込めません。ほかのソフトウェアでファイルを開いていないか、保存先に十分な空き容量があるかを確認してください。\n" + str(e))

        def done(info):
            self.dsm.setText(path["dsm"])
            try:
                self._report(path, info, o)
            except OSError as e:
                self._warn(f"DSMとオルソ画像は作成されましたが、処理結果の記録を書き込めませんでした。記録のファイルを、ほかのソフトウェアで開いていないか確認してください。\n{e}")
            for k, t in (("dsm", "DSM"), ("ortho", "オルソ画像")):
                lay = QgsRasterLayer(path[k], f"{n}_{t}")
                if lay.isValid():
                    QgsProject.instance().addMapLayer(lay)
            self.made = {k: path[k] for k in ("dsm", "ortho")}
            self.looks = {}
            self._page(2)
            self.msg.setText("DSMとオルソ画像を作成し、QGISに追加しました。" + self._autosave())
        self._run(work, done)

    def _report(self, path, info, o):
        s, f = self.project.stats, []
        f.append(f"FG Orthophoto Maker　{datetime.datetime.now():%Y-%m-%d %H:%M}")
        f.append(f"座標系：{self._crs.authid()} {self._crs.description()}")
        if self.placed == "gcp":
            f.append("高さの基準：基準点の標高に合わせた値です。国土地理院の標高タイルから標高を取得した場合は、東京湾平均海面（T.P.）を基準とします。")
        f.append("カメラの設定：写真に記録された情報から自動で設定" if self.project.digital
                 else f"カメラの設定：レンズの焦点距離 {self.focal.value():g} mm、フィルムの画像サイズ {self.film.value():g} mm")
        f.append(f"写真合わせ：写真 {len(self.project.use)}/{len(self.photos)} 枚、共通点 {s['points']:,} 点、"
                 f"再投影誤差の中央値 {s['reproj']:.2f} px、90パーセンタイル値 {s['reproj90']:.2f} px（画像枠の幅 {s['size']} px）")
        f += [re.sub("<[^>]*>", " ", t).split("続けて、")[0] for t in self.fit_text]
        for q in self.resid.values():
            f.append(f"　{q['name']}（用途：{dict(ROLES)[q['role']]}、登録した写真：{q['n']}枚）　"
                     f"ΔE {q['de']:+.3f} m、ΔN {q['dn']:+.3f} m、ΔH {q['dh']:+.3f} m")
        f.append(f"出力：DSMの解像度 {o['dsm_res']:g} m、オルソ画像の解像度 {o['ortho_res']:g} m、"
                 f"高さの計算に使用した写真の組 {info['pairs']}、補間した範囲の割合 {info['filled'] * 100:.1f}%")
        if info["dev50"] is not None:
            f.append(f"写真の組による高さの差：中央値 {info['dev50']:.2f} m、90パーセンタイル値 {info['dev90']:.2f} m")
        f += self._extra_text(info.get("extra"))
        f.append("注：DSMは、樹木や建物の上面を含む高さです。地盤の高さではありません。")
        text = "\n".join(f)
        self.log.setPlainText(text)
        with open(path["report"], "w", encoding="utf-8-sig") as h:
            h.write(text + "\n")
        with open(path["cams"], "w", encoding="utf-8-sig", newline="") as h:
            w = csv.writer(h)
            w.writerow(["photo", "E", "N", "H", "tilt_deg", "kappa_deg"])
            for c in self.project.cameras():
                w.writerow([c["name"], *(f"{c[k]:.2f}" for k in ("e", "n", "h", "tilt", "kappa"))])

    # ================================================================ 5 斜め画像
    def _slope_set(self, pts):
        """範囲を設定し、地図に線で示す。pts: 下端の線の両端、上端の地点"""
        self.slope = pts
        self.model.set_line(None)
        if self.band is not None:
            self.canvas.scene().removeItem(self.band)
            self.band = None
        if not pts:
            return self._range_text()
        self.l_slope.setText("斜面の範囲を指定しています。")
        q = [QgsPointXY(*p) for p in pts]
        if len(pts) == 3:
            try:
                s = oblique.Plane(*pts, 0)
            except SfmError as e:
                self._slope_set([])
                return self._warn(str(e))
            d = s.width * s.back
            q = [QgsPointXY(*p) for p in (pts[0], pts[1], pts[1] + d, pts[0] + d, pts[0])]
            self.model.set_line([np.asarray(p)[:2] for p in (pts[0], pts[1], pts[1] + d, pts[0] + d)])
            self.l_slope.setText(f"地図で範囲を指定しました。大きさは、横幅 {s.length:.1f} m、奥行き（水平距離）{s.width:.1f} m です。斜面の向きは、北から時計回りに {s.azimuth:.0f}° です。")
            self._range_text()
        self.band = QgsRubberBand(self.canvas)
        self.band.setColor(RED)
        self.band.setWidth(3)
        for p in q:
            p = self._to(p, self._crs, self.canvas.mapSettings().destinationCrs())
            if p:
                self.band.addPoint(p)

    def _range_text(self):
        """範囲と向きの指定の状態を、文で示す"""
        f, k = self.frame, self.auto_angle.currentData()
        if f:
            w = f["window"]
            self.l_slope.setText(f"3Dモデルで範囲を指定しました。大きさは、横 {w[1] - w[0]:.1f} m、縦 {w[3] - w[2]:.1f} m です。向きは、方位 {f['az']:.0f}°、角度 {f['tilt']:.0f}° です。")
        elif not self.slope:
            self.l_slope.setText("斜面の範囲は、指定されていません。")
        self.auto_angle.setEnabled(not f)
        self.angle.setEnabled(k is False and not f)
        self.b_clear.setEnabled(bool(f or self.slope))
        if f:
            t = "3Dモデルで囲んだ範囲が、囲んだときの向きで出力されます。"
        elif k == "view":
            t = "地図で指定した範囲が、3Dモデルに表示されている向きで出力されます。" if self.slope else "3Dモデルに表示されている範囲が、表示されている向きで出力されます。"
        else:
            t = "地図で指定した範囲が、斜面の下端の線を正面にした向きで出力されます。" if self.slope else "「地図で指定」または「3Dモデルで指定」を押して、範囲を指定してください。"
        self.l_range.setText(t)

    def _set_frame(self, f):
        """3Dモデルで囲んだ範囲を設定する。地図で指定した範囲とは、どちらか一方だけを使う"""
        if f:
            self._slope_set([])
            self.auto_angle.setCurrentIndex(2)
        self.frame = f
        self.b_box.setChecked(False)
        self.model.set_frame(f)
        self._range_text()
        self._hint_default()

    def _range_clear(self):
        self._stop_pick()
        self._slope_set([])
        self._set_frame(None)
        if self.auto_angle.currentData() == "view":
            self.auto_angle.setCurrentIndex(0)
        self.msg.setText("範囲の指定を解除しました。")

    def _box_pick(self):
        """3Dモデルの上で、ドラッグして範囲を囲む"""
        if not self.model.picking and self.model.data is None:
            self.b_box.setChecked(False)
            return self._warn("3Dモデルを表示できていません。「4 DSM・オルソ画像生成」でDSMを作成するか、「参照」を押して、作成済みのDSMを選択してください。")
        on = not self.model.picking
        self._page(2)
        self.model.set_picking(on)
        self.b_box.setChecked(on)
        self._hint_default()

    def _model_load(self):
        """3Dモデルを用意する。すでに読み込んでいれば何もしない"""
        src = self.dsm.text().strip()
        if self.tabs.currentIndex() == 3 and os.path.isfile(self.made.get("dsm", "")):
            src = self.made["dsm"]
        if not os.path.isfile(src):
            self.model.set_data(None)
            self.model_key = None
            return
        tex = self.made.get("ortho") if self.made.get("dsm") == src else None
        if not tex or not os.path.isfile(tex):
            t = os.path.join(os.path.dirname(src), os.path.basename(src).replace("_dsm", "_ortho"))
            tex = t if t != src and os.path.isfile(t) else None
        key = (src, os.path.getmtime(src), tex and os.path.getmtime(tex))
        if key == self.model_key:
            return self._painter()
        if self.worker is not None:
            return

        def done(m):
            if self.model_key is None or self.model_key[0] != src:
                self.looks = {}
            self.model_key, self.paint_key = key, None
            self.model.set_painter(None)
            self.model.set_data(m)
            self._painter()
            self._look()
            if not tex:
                self.msg.setText("同じフォルダにオルソ画像が見つからないため、3Dモデルを陰影で表示しています。")
        self.model.loading = True
        self._run(lambda progress: Model(src, tex, lambda p, _=None: progress(p)), done)

    def _painter(self):
        """元の写真を3Dモデルに貼り付ける準備をする。写真の位置とDSMの座標が合っているときだけ使う"""
        k = (id(self.project.block), self.model_key) if self._aligned() and self.placed else None
        if k == self.paint_key:
            return
        self.paint_key = k
        ok = k is not None
        if ok:
            c = QgsCoordinateReferenceSystem.fromWkt(self.model.data.wkt) if self.model.data.wkt else None
            ok = c is not None and c.authid() == self._crs.authid()
        self.model.set_painter(Painter(self.project) if ok else None)

    def _face(self):
        if self.model.data is not None and not self.model.face():
            self.msg.setText("画面の中央に斜面が表示されていないため、向きを決められませんでした。斜面が画面の中央に来るように移動してください。")

    def _slope_ready(self):
        if not self.placed:
            self._warn("地図合わせ処理が完了していません。先に「3 地図合わせ」を実行してください。")
        else:
            return True
        return False

    def _slope_pick(self):
        if self._slope_ready():
            self._stop_pick()
            self._set_frame(None)
            self._slope_set([])
            self.mode = ["slope", []]
            self._ask_map("斜面の下端の線の、一方の端をクリックしてください（1/3）。")

    def _slope_clicked(self, p):
        q = self._to(p, self.canvas.mapSettings().destinationCrs(), self._crs)
        if q is None:
            self._back()
            return self._warn("クリックした地点の座標を、選択した座標系に変換できません。「出力に使用する座標系」が、対象地域に合っているかを確認してください。")
        pts = self.mode[1]
        pts.append(np.array([q.x(), q.y()]))
        if len(pts) < 3:
            self._slope_set(list(pts))
            return self._ask_map("斜面の下端の線の、もう一方の端をクリックしてください（2/3）。" if len(pts) == 1 else
                                 "斜面の上端にある地点をクリックしてください（3/3）。")
        self._stop_pick()
        self._return()
        self._slope_set(list(pts))
        if len(self.slope) == 3 and self.model.data is not None:
            self._page(2)
            self.model.face_slope()

    def _slope_dsm(self):
        p, _ = QFileDialog.getOpenFileName(self, "DSMを選択", self.out.text(), "DSM (*.tif *.tiff)")
        if p:
            self.dsm.setText(p)
            self._model_load()

    def _slope_build(self):
        if not self._slope_ready():
            return
        kind = "view" if self.frame else self.auto_angle.currentData()
        if len(self.slope) != 3 and kind != "view":
            return self._warn("斜面の範囲が指定されていません。「地図で指定」または「3Dモデルで指定」を押して、範囲を指定してください。3Dモデルに表示されている範囲をそのまま出力する場合は、「投影する向き」で「3Dモデルの表示と同じ向き」を選択してください。")
        src, d = self.dsm.text().strip(), self.out.text().strip()
        n, m = self.prefix.text().strip() or "airphoto", self.slope_name.text().strip() or "slope1"
        if not os.path.isfile(src):
            return self._warn("DSMのファイルが指定されていないか、見つかりません。「4 DSM・オルソ画像生成」でDSMを作成するか、「参照」を押して、作成済みのDSMを選択してください。")
        if not os.path.isdir(d):
            return self._warn("保存先フォルダが指定されていないか、見つかりません。「4 DSM・オルソ画像生成」で、保存先フォルダを選択してください。")
        if any(c in n + m for c in '\\/:*?"<>|'):
            return self._warn('ファイル名の接頭辞または画像の名称に、使用できない文字が含まれています。次の文字を除いてください：\\ / : * ? " < > |')
        ds = gdal.Open(src)
        c = QgsCoordinateReferenceSystem.fromWkt(ds.GetProjection()) if ds else None
        ds = None
        if c is not None and c.authid() and self._crs.authid() and c.authid() != self._crs.authid():
            return self._warn(f"DSMの座標系（{c.authid()}）が、「出力に使用する座標系」（{self._crs.authid()}）と異なります。現在の座標系で作成したDSMを選択してください。")
        opt = dict(balance=self.balance.isChecked())
        if len(self.slope) == 3:
            opt.update(line=self.slope[:2], top=self.slope[2], angle=self.angle.value() if kind is False else None)
        if kind == "view":
            if self.model.data is None:
                return self._warn("3Dモデルを表示できていません。「4 DSM・オルソ画像生成」でDSMを作成するか、「参照」を押して、作成済みのDSMを選択してください。")
            f = self.frame
            opt["view"] = (f["center"], f["az"], f["tilt"]) if f else self.model.view()
            if len(self.slope) != 3:
                opt["window"] = f["window"] if f else self.model.visible()
                if opt["window"] is None:
                    return self._warn("3Dモデルが画面に表示されていません。「全体を表示」を押してから、出力する範囲を表示してください。")
        path, note = [os.path.join(d, f"{n}_{m}.{e}") for e in ("tif", "txt")]
        if not self._overwrite([path, note]):
            return
        self.v_slope.show_photo(None)
        pr, pts, res = self.project, list(self.slope), self.res_s.value()
        how = {True: "DSMから自動で決定", False: "数値で指定", "view": "3Dモデルの表示と同じ向き"}[kind]

        def work(progress):
            try:
                return pr.slope(src, res, path, progress=progress, **opt)
            except (RuntimeError, PermissionError) as e:
                raise SfmError("ファイルを書き込めません。ほかのソフトウェアでファイルを開いていないか、保存先に十分な空き容量があるかを確認してください。\n" + str(e))

        def done(r):
            t = [f"投影した角度：{r['angle']:.1f}°（{how}）",
                 f"斜面の向き：北から時計回りに {r['azimuth']:.0f}°",
                 f"画像の大きさ：横 {r['length']:.1f} m、縦 {r['height']:.1f} m（{r['nx']}×{r['ny']} 画素）",
                 f"使用した写真：{r['photos']} 枚", *self._extra_text(r["extra"])]
            self.l_out.setText("<br>".join(t))
            try:
                with open(note, "w", encoding="utf-8-sig") as h:
                    h.write("\n".join([f"FG Orthophoto Maker　{datetime.datetime.now():%Y-%m-%d %H:%M}", *t, f"解像度：{res:g} m",
                                       f"座標系：{self._crs.authid()} {self._crs.description()}",
                                       *(f"{k}：E {p[0]:.2f}、N {p[1]:.2f}" for k, p in zip(("下端の線の端1", "下端の線の端2", "上端の地点"), pts)),
                                       *([f"画像の基準の地点：E {opt['view'][0][0]:.2f}、N {opt['view'][0][1]:.2f}"] if "view" in opt else []),
                                       "使用したDSM：" + src]) + "\n")
            except OSError as e:
                self._warn(f"斜め画像は作成されましたが、記録のファイルを書き込めませんでした。記録のファイルを、ほかのソフトウェアで開いていないか確認してください。\n{e}")
            lay = QgsRasterLayer(path, f"{n}_{m}")
            if lay.isValid():
                QgsProject.instance().addMapLayer(lay)
            self.v_slope.show_photo(Photo(path))
            self.b_slope.show()
            self._page(3)
            self.v_slope.fit()
            k = re.fullmatch(r"(.*?)(\d+)", m)
            self.slope_name.setText(f"{k[1]}{int(k[2]) + 1}" if k else m + "2")
            self._autosave()
            self.msg.setText("斜め画像を作成し、QGISに追加しました。なお、座標は画像の左下を原点とする長さ（m）であるため、地図には重なりません。")
        self._run(work, done)

    # ================================================================ 保存と終了
    @staticmethod
    def _autosaves():
        """自動で保存したファイル。新しい順"""
        try:
            return sorted((os.path.join(AUTO, f) for f in os.listdir(AUTO) if f.endswith(".fgsfm")), key=os.path.getmtime, reverse=True)
        except OSError:
            return []

    def _autosave(self):
        """1つの段階が終わるたびに保存する。保存先を決めていないときは、QGISの設定フォルダに新しい5件までを残す。"""
        try:
            if not self.file:
                os.makedirs(AUTO, exist_ok=True)
                for f in [f for f in self._autosaves() if os.path.basename(f) != self.auto][4:]:
                    os.remove(f)
            self._write(self.file or os.path.join(AUTO, self.auto))
        except (SfmError, OSError):
            return "なお、作業の経過を自動で保存できませんでした。「プロジェクトを保存」を押して、保存してください。"
        return "作業の経過は、自動で保存されました。"

    def _resume(self):
        q = self._autosaves()
        if not q:
            return self._warn("自動で保存された作業が見つかりません。「プロジェクトを開く」を押して、保存したプロジェクトファイルを選択してください。")
        self.load_from(q[0])

    def _save(self):
        if not self.photos:
            return self._warn("保存する内容がありません。先に、写真を追加してください。")
        p, _ = QFileDialog.getSaveFileName(self, "プロジェクトを保存", self.file or "", "FG Orthophoto Maker プロジェクトファイル (*.fgsfm)")
        if p:
            self.save_to(p if p.lower().endswith(".fgsfm") else p + ".fgsfm")

    def _write(self, p):
        num = {k: getattr(self, k).value() for k in NUMBERS}
        x = dict(num, crs=self._crs.toWkt(), placed=self.placed, resid=self.resid, fit_text=self.fit_text, made=self.made,
                 gps=self.c_gps.isChecked(), way=self._way_get(), off=sorted([int(i), int(j)] for i, j in self.off), size=self.size.currentData(), balance=self.balance.isChecked(),
                 single=self.single.isChecked(), out=self.out.text(), prefix=self.prefix.text(), log=self.log.toPlainText(),
                 dsm=self.dsm.text(), slope=[[float(v) for v in q] for q in self.slope], frame=self.frame, auto_angle=self.auto_angle.currentData(),
                 slope_name=self.slope_name.text(), score=[[k, int(i), float(self.score[id(g), i])] for k, g in enumerate(self.gcps) for i in g.obs if (id(g), i) in self.score],
                 saved=f"{datetime.datetime.now():%Y-%m-%d %H:%M}")
        pl.save(p, self.project or pl.Project(list(self.photos), self.focal.value(), self.film.value()), self.gcps, x)

    def save_to(self, p):
        try:
            self._write(p)
            self.file = p
            self._title()
            self.msg.setText("プロジェクトファイルを保存しました：" + p)
        except (SfmError, OSError) as e:
            self._warn(f"プロジェクトファイルを保存できませんでした。保存先への書き込みが許可されているか、十分な空き容量があるかを確認してください。\n{e}")

    def _title(self):
        self.setWindowTitle("FG Orthophoto Maker" + (f" - {os.path.basename(self.file)}" if self.file else ""))

    def _load(self):
        p, _ = QFileDialog.getOpenFileName(self, "プロジェクトを開く", "", "FG Orthophoto Maker プロジェクトファイル (*.fgsfm)")
        if p:
            self.load_from(p)

    def load_from(self, p):
        def done(r):
            pr, gcps, x, scene = r
            self.photos, self.gcps = pr.photos, gcps
            self.score = {(id(gcps[k]), i): v for k, i, v in x.get("score", [])}
            self._slope_set([])
            self.v_slope.show_photo(None)
            self.b_slope.hide()
            self.l_out.setText("")
            k = self.film_kind.findData(x["film"])
            self.film_kind.setCurrentIndex(k if k >= 0 else self.film_kind.count() - 1)
            if "size" in x:
                self.size.setCurrentIndex(max(self.size.findData(x["size"]), 0))
            for n in NUMBERS:
                if n in x:
                    getattr(self, n).setValue(x[n])
            self._crs = QgsCoordinateReferenceSystem.fromWkt(x["crs"])
            self.crs.blockSignals(True)
            self.crs.setCrs(self._crs)
            self.crs.blockSignals(False)
            self._invalidate()
            for w, n in ((self.c_gps, "gps"), (self.balance, "balance"), (self.single, "single")):
                if n in x:
                    w.setChecked(x[n])
            for w, n in ((self.out, "out"), (self.prefix, "prefix"), (self.dsm, "dsm"), (self.slope_name, "slope_name")):
                if n in x:
                    w.setText(x[n])
            if "dsm" not in x:                              # 前に開いていたプロジェクトのDSMが残らないようにする
                self.dsm.setText("")
            self._set_frame(None)
            self.model.set_data(None)
            self.model_key = None
            self.auto_angle.setCurrentIndex({True: 0, False: 1}.get(x.get("auto_angle", True), 2))
            self.log.setPlainText(x.get("log", ""))
            self.made = x.get("made", {})
            self.file = None if os.path.dirname(os.path.abspath(p)) == os.path.abspath(AUTO) else p
            if not self.file:
                self.auto = os.path.basename(p)
            self._title()
            k = 0
            if pr.free is not None:
                self.project, self.off, k = pr, {tuple(q) for q in x["off"]} if "off" in x else set(pr.off), 1
                self._show_align(scene)
                if pr.metric and x.get("placed") == "height":        # 以前の版の、撮影高度による仮の縮尺は使わない
                    pr.block, pr.metric = pr.free, False
                elif pr.metric and x.get("placed"):
                    self.placed, self.resid, self.fit_text, k = x["placed"], x["resid"], x["fit_text"], 2
                    self.l_fit.setText("<br>".join(self.fit_text))
                    self._slope_set([np.array(q) for q in x.get("slope", [])])
                    if x.get("frame"):
                        self._set_frame(x["frame"])
                    full = self.project.gsd()
                    self._gsd_note(full)
            self._refresh()
            self._way_set(x.get("way") or x.get("placed") or ("gcp" if gcps else "gps"))
            self.looks = {}
            lost = []
            if k == 2 and self.made:
                lost = [f for f in self.made.values() if not os.path.isfile(f)]
                k = 3 if not lost else 2
            self.tabs.setCurrentIndex((0, 1, 2, 3)[k])
            self.msg.setText("プロジェクトを開きました。" + ("写真の追加までが完了しています。続けて、「2 写真合わせ」に進んでください。", "写真合わせまでが完了しています。続けて、「3 地図合わせ」に進んでください。",
                             "地図合わせ処理までが完了しています。続けて、「4 DSM・オルソ画像生成」に進んでください。",
                             "DSMとオルソ画像の作成までが完了しています。設定を変更して作成し直すほか、「5 斜め画像」に進むこともできます。")[k])
            if lost:
                self._warn("以前に作成した、次のファイルが見つかりません。移動または削除された可能性があります。「4 DSM・オルソ画像生成」で作成し直すことができます。\n" + "\n".join(lost))

        def work(progress):
            pr, gcps, x = pl.load(p, sub(progress, 0, 70))
            return pr, gcps, x, SceneData(pr, sub(progress, 70, 100)) if pr.free is not None else None
        self._run(work, done)

    def showEvent(self, e):
        super().showEvent(e)
        self._map_marks()
        self._slope_set(self.slope)

    def closeEvent(self, e):
        self._stop_pick()
        super().closeEvent(e)
        self._map_marks_clear()

    def _map_marks_clear(self):
        if self.band is not None:
            self.canvas.scene().removeItem(self.band)
            self.band = None
        for m in self.marks:
            self.canvas.scene().removeItem(m)
        self.marks = []

    def shutdown(self):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait()
            self.worker = None
        self._stop_pick()
        self._map_marks_clear()
        self.album.loader.close()
        self.model.close_paint()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:            # Esc で画面を閉じず、クリックの指定だけをやめる
            self._stop_pick()
        else:
            super().keyPressEvent(e)
