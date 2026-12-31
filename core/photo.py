# -*- coding: utf-8 -*-
"""空中写真の読み込みと、画像枠(フィルムの写っている四角)の検出。

写真座標は、枠の中心を原点、右を x、上を y とし、焦点距離で割った値(正規化座標)で扱う。
"""
import math
import os
import re
import struct

import numpy as np
from osgeo import gdal

from .common import SfmError

gdal.UseExceptions()


THERMAL = "FGThermalOrtho"            # FG Thermal Ortho が作った画像の目印


class Photo:
    def __init__(self, path):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        try:
            ds = gdal.Open(path)
        except RuntimeError as e:
            raise SfmError(f"画像を開けません。ファイルが壊れているか、対応していない形式の可能性があります：{path}\n{e}")
        self.width, self.height, self.bands = ds.RasterXSize, ds.RasterYSize, ds.RasterCount
        self.dtype = ds.GetRasterBand(1).DataType
        self.palette = ds.GetRasterBand(1).GetColorTable() is not None and self.bands == 1
        self.frame = (0.0, 0.0, float(self.width), float(self.height))   # 左, 上, 右, 下 (px)
        self.auto = False            # 枠を自動で見つけたか
        self._range = None
        self._extra(ds)
        self.meta = read_meta(path, ds, self.width, self.height, self.note.startswith(THERMAL))

    def _extra(self, ds):
        """可視光のほかに記録されたバンド(FG Thermal Ortho の温度など)を調べる。

        extra: [(ファイル, バンド番号)]、scale: 可視光が何倍で記録されているか、note: 値の読み方の説明
        """
        self.note = (ds.GetMetadataItem("TIFFTAG_IMAGEDESCRIPTION") or "").strip()
        self.extra, self.scale = [], None
        k = re.search(r"rgb=DN/(\d+)", self.note)
        if k:
            self.scale = float(k[1])
        if self.bands >= 4:
            for i in range(4, self.bands + 1):
                b = ds.GetRasterBand(i)
                if b.GetColorInterpretation() == gdal.GCI_AlphaBand and not self.note.startswith(THERMAL):
                    continue
                if b.DataType != gdal.GDT_Byte or self.note.startswith(THERMAL):
                    self.extra.append((self.path, i))
        elif self.bands == 3 and self.name.endswith("_RGB"):         # 可視光と温度が別のファイルの場合
            p = os.path.join(os.path.dirname(self.path), self.name[:-4] + "_LWIR.tif")
            q = gdal.Open(p) if os.path.isfile(p) else None
            if q is not None and (q.RasterXSize, q.RasterYSize) == (self.width, self.height):
                self.extra, self.scale = [(p, 1)], 1.0
                self.note = (q.GetMetadataItem("TIFFTAG_IMAGEDESCRIPTION") or "").strip()

    @property
    def celsius(self):
        """温度への換算 (倍率, 加算値)。温度でなければ None"""
        k = re.search(r"temp_c=DN\*([\d.eE+-]+?)([+-][\d.]+)(?:\s|$)", self.note) if self.note.startswith(THERMAL) else None
        return (float(k[1]), float(k[2])) if k else None

    def read_extra(self, x0, y0, w, h, ow, oh):
        """追加のバンドを、値を変えずに読む(明るさの調整はしない)。(高さ, 幅, バンド) の float32。値のない所は NaN"""
        out = []
        for p, i in self.extra:
            ds = gdal.Open(p)
            nd = ds.GetRasterBand(i).GetNoDataValue()
            nd = 0 if nd is None else nd
            v = gdal.Translate("", ds, format="VRT", bandList=[i], noData=nd)     # 縮小するときに、値のない画素を混ぜない
            a = v.GetRasterBand(1).ReadAsArray(int(x0), int(y0), int(w), int(h), buf_xsize=int(ow), buf_ysize=int(oh),
                                               resample_alg=gdal.GRIORA_Average if ow < w * .999 else gdal.GRIORA_NearestNeighbour)
            a = a.astype(np.float32)
            a[a == nd] = np.nan
            out.append(a)
        return np.stack(out, -1)

    @property
    def digital(self):
        """デジタルカメラの写真か(画像全体が画面で、縁を探す必要がない)"""
        return self.meta.get("ratio") is not None

    @property
    def is_color(self):
        return self.bands >= 3 or self.palette

    @property
    def size(self):
        """枠の大きさ(px)。ほぼ正方形なら縦横の平均、長方形なら長い方。"""
        a, b, c, d = self.frame
        w, h = c - a, d - b
        return (w + h) / 2 if abs(w - h) < .05 * max(w, h) else max(w, h)

    @property
    def center(self):
        a, b, c, d = self.frame
        return (a + c) / 2, (b + d) / 2

    # ---- 読み込み ----
    def _open(self):
        ds = gdal.Open(self.path)
        return gdal.Translate("", ds, format="VRT", rgbExpand="rgb") if self.palette else ds

    def _to8(self, a):
        if a.dtype == np.uint8:
            return a
        if self.scale:
            return np.clip(np.rint(a.astype(np.float32) / self.scale), 0, 255).astype(np.uint8)
        if self._range is None:
            s = self._open().GetRasterBand(1).ReadAsArray(
                buf_xsize=min(self.width, 1000), buf_ysize=min(self.height, 1000)).astype(float)
            lo, hi = np.percentile(s, [0.5, 99.5])
            self._range = (lo, max(hi - lo, 1e-6))
        lo, w = self._range
        return np.clip((a.astype(np.float32) - lo) / w * 255, 0, 255).astype(np.uint8)

    def read(self, x0, y0, w, h, ow, oh, color=False):
        """画像の (x0,y0)から w×h を ow×oh に縮小して読む。(高さ, 幅, バンド) の uint8。"""
        ds = self._open()
        n = 3 if ds.RasterCount >= 3 else 1
        alg = gdal.GRIORA_Average if ow < w * .999 else gdal.GRIORA_Bilinear
        out = [self._to8(ds.GetRasterBand(b + 1).ReadAsArray(
            int(x0), int(y0), int(w), int(h), buf_xsize=int(ow), buf_ysize=int(oh),
            resample_alg=alg)) for b in range(n)]
        a = np.stack(out, -1)
        if color:
            return a if n == 3 else np.repeat(a, 3, -1)
        return a if n == 1 else (a @ np.float32([.299, .587, .114]))[..., None].astype(np.uint8)

    def working(self, size):
        """枠の部分を、幅が size px ほどになるよう縮小した白黒画像と、その変換を返す。"""
        a, b, c, d = self.frame
        x0, y0 = max(int(a), 0), max(int(b), 0)
        x1, y1 = min(int(np.ceil(c)), self.width), min(int(np.ceil(d)), self.height)
        s = min(1.0, size / self.size)
        ow, oh = max(int(round((x1 - x0) * s)), 8), max(int(round((y1 - y0) * s)), 8)
        img = self.read(x0, y0, x1 - x0, y1 - y0, ow, oh)[..., 0]
        return Working(img, x0, y0, ow / (x1 - x0), oh / (y1 - y0))

    # ---- 枠の検出 ----
    def detect_frame(self):
        """中央から外へ見ていき、黒(または白)の縁に当たったところを枠の端とする。"""
        if self.digital:
            self.frame, self.auto = (0.0, 0.0, float(self.width), float(self.height)), True
            return True
        s = min(1.0, 1600 / max(self.width, self.height))
        ow, oh = int(round(self.width * s)), int(round(self.height * s))
        g = self.read(0, 0, self.width, self.height, ow, oh)[..., 0].astype(np.float32)
        lo, hi = np.percentile(g, [0.3, 99.7])
        found, edges = [], []
        for axis in (0, 1):
            n = g.shape[1 - axis]
            m = g.shape[axis]
            mid = g[int(m * .2):int(m * .8)] if axis == 0 else g[:, int(m * .2):int(m * .8)].T
            dark = (mid < lo + 14).mean(0)
            white = (mid > hi - 6).mean(0)
            bar = (dark > .75) | (white > .9)
            k = int(n * .33)
            left = np.nonzero(bar[:k])[0]
            right = np.nonzero(bar[n - k:])[0]
            a = left[-1] + 1 if len(left) else 0
            b = n - k + right[0] if len(right) else n
            found += [len(left) > 0, len(right) > 0]
            edges.append((a / n, b / n))
        (xa, xb), (ya, yb) = edges
        w, h = (xb - xa) * self.width, (yb - ya) * self.height
        ok = all(found) and abs(w - h) < .04 * max(w, h) and w > .6 * self.width
        self.auto = bool(ok)
        if ok:
            self.frame = tuple(self._refine(xa * self.width, ya * self.height,
                                            xb * self.width, yb * self.height, lo, hi))
        else:
            self.frame = (0.0, 0.0, float(self.width), float(self.height))
        return self.auto

    def edge_step(self, axis, pos, low):
        """pos の内側と外側の明るさの差。枠の端なら大きい。"""
        n, m = (self.width, self.height) if axis == 0 else (self.height, self.width)
        r = max(int(n * .006), 4)
        p = int(pos)
        if p - r < 0 or p + r > n:
            return -1e9 if not 0 <= pos <= n else 0.0
        q0, q = int(m * .2), int(m * .6)
        k = min(q, 800)
        if axis == 0:
            s = self.read(p - r, q0, 2 * r, q, 2 * r, k)[..., 0].astype(float).mean(0)
        else:
            s = self.read(q0, p - r, q, 2 * r, k, 2 * r)[..., 0].astype(float).mean(1)
        return float((s[r:].mean() - s[:r].mean()) * (1 if low else -1))

    def _refine(self, a, b, c, d, lo, hi):
        """見つけた端のまわりを原寸で読み直し、明るさが最も急に変わる位置を求める。"""
        r = max(int(max(self.width, self.height) / 1600 * 3), 4)
        out = []
        for vert, pos in ((1, a), (0, b), (1, c), (0, d)):
            n, m = (self.width, self.height) if vert else (self.height, self.width)
            p0, p1 = max(int(pos) - r, 0), min(int(pos) + r + 1, n)
            q0, q = int(m * .2), int(m * .6)
            k = min(q, 800)
            if vert:
                s = self.read(p0, q0, p1 - p0, q, p1 - p0, k)[..., 0].astype(np.float32)
            else:
                s = self.read(q0, p0, q, p1 - p0, k, p1 - p0)[..., 0].T.astype(np.float32)
            prof = np.median(s, 0)
            g = np.abs(np.diff(prof))
            out.append(p0 + (g * (np.arange(len(g)) + 1)).sum() / g.sum() if g.sum() > 5 else pos)
        return out


def fix_frames(photos):
    """同じカメラの写真は枠の大きさがそろうことを使い、検出し損ねた辺を直す。直した写真の名前を返す。"""
    q = [p for p in photos if p.auto and not p.digital]
    out = []
    if len(q) < 3:
        return out
    med = [float(np.median([p.frame[2] - p.frame[0] for p in q])),
           float(np.median([p.frame[3] - p.frame[1] for p in q]))]
    for p in q:
        f = list(p.frame)
        for k in (0, 1):
            if abs(f[k + 2] - f[k] - med[k]) < .004 * med[k]:
                continue
            a = p.edge_step(k, f[k + 2] - med[k], True), (f[k + 2] - med[k], f[k + 2])
            b = p.edge_step(k, f[k] + med[k], False), (f[k], f[k] + med[k])
            f[k], f[k + 2] = max(a, b)[1]
        if tuple(f) != p.frame:
            p.frame = tuple(f)
            out.append(p.name)
    return out


def read_meta(path, ds, w, h, cropped=False):
    """撮影情報(EXIF、DJIのXMP)から、焦点距離・位置・レンズの歪みを読む。

    ratio: 焦点距離÷長い辺、lens: 歪み、lon/lat/alt: 位置、rel: 離陸地点からの高さ、sig: 位置の誤差(水平, 高さ)
    """
    m = {}
    e = dict(ds.GetMetadata() or {})
    e.update(ds.GetMetadata("EXIF") or {})
    tif = path.lower().endswith((".tif", ".tiff"))
    if tif and "EXIF_FocalLengthIn35mmFilm" not in e:
        e.update(_tiff_exif(path))

    def num(k):
        v = [float(t) for t in re.findall(r"-?\d+\.?\d*", e.get("EXIF_" + k, ""))]
        return v or None
    f35 = num("FocalLengthIn35mmFilm")
    if f35 and f35[0] > 0:
        m["ratio"] = f35[0] / 43.267 * math.hypot(w, h) / max(w, h)
    la, lo, al = num("GPSLatitude"), num("GPSLongitude"), num("GPSAltitude")
    if la and lo and len(la) == 3 and len(lo) == 3 and any(la + lo):
        m["lat"] = (la[0] + la[1] / 60 + la[2] / 3600) * (-1 if e.get("EXIF_GPSLatitudeRef", "N")[:1] == "S" else 1)
        m["lon"] = (lo[0] + lo[1] / 60 + lo[2] / 3600) * (-1 if e.get("EXIF_GPSLongitudeRef", "E")[:1] == "W" else 1)
        m["alt"] = al[0] if al else None
        m["sig"] = (3.0, 5.0)
    if tif:
        x = "".join(ds.GetMetadata_List("xml:XMP") or []).encode("utf-8")
    elif not path.lower().endswith((".jpg", ".jpeg")):
        return m
    else:
        try:
            with open(path, "rb") as f:
                x = f.read(400000)
        except OSError:
            return m
    i = x.find(b"drone-dji:")
    if i < 0:
        return m
    x = x[max(i - 3000, 0):i + 8000].decode("latin-1")

    def dji(k):
        v = re.search(r"drone-dji:" + k + r'(?:="|>)([^"<]*)', x)
        return v.group(1) if v else None

    def val(k):
        try:
            return float(dji(k))
        except (TypeError, ValueError):
            return None
    la, lo, al = val("GpsLatitude"), val("GpsLongitude") or val("GpsLongtitude"), val("AbsoluteAltitude")
    if la and lo and al is not None:
        m.update(lat=la, lon=lo, alt=al, rel=val("RelativeAltitude"))
        if val("RtkFlag") == 50:
            s = [val(k) or .03 for k in ("RtkStdLon", "RtkStdLat", "RtkStdHgt")]
            m["sig"] = (max(s[0], s[1], .01) * 1.5, max(s[2], .02) * 1.5)
            m["rtk"] = True
    full = val("CalibratedOpticalCenterX")          # 縮小した写真でも使えるよう、元の幅に対する比にする
    p = val("GimbalPitchDegree")
    if p is not None:
        m["pitch"] = p
        if val("GimbalYawDegree") is not None:
            m["pose"] = (val("GimbalYawDegree"), p, val("GimbalRollDegree") or 0.0)      # 北から時計回り、水平から上向き、傾き
    if cropped:                                     # 一部を切り抜いた画像。歪みの中心が記録とずれるので、写真の重なりから求める
        f = val("CalibratedFocalLength")
        if f and "ratio" in m and abs(f / max(w, h) / m["ratio"] - 1) < .04:
            m["ratio"] = f / max(w, h)
        return m
    if val("CalibratedFocalLength") and full:
        m["ratio"] = val("CalibratedFocalLength") / (2 * full)
    d = dji("DewarpData")
    if d and ";" in d and full and val("DewarpFlag") == 0:
        try:
            q = [float(t) for t in d.split(";")[1].split(",")]
        except ValueError:
            q = []
        if len(q) == 9 and q[0] > 0 and abs(q[0] / (2 * full) / m.get("ratio", 1) - 1) < .1:
            m["ratio"] = q[0] / (2 * full)
            # OpenCV の並び(k1,k2,p1,p2,k3、y は下向き)を、y が上向きの式に直す
            m["lens"] = [0.0, q[2] / q[0], -q[3] / q[0], q[4], q[5], q[8], -q[6], q[7]]
    return m


class Working:
    """縮小した枠内画像。px ⇔ 元画像 px ⇔ 正規化座標 の変換を持つ。"""

    def __init__(self, img, x0, y0, sx, sy):
        self.img, self.x0, self.y0, self.sx, self.sy = img, x0, y0, sx, sy

    def to_full(self, uv):
        return np.column_stack([uv[:, 0] / self.sx + self.x0, uv[:, 1] / self.sy + self.y0])

    def from_full(self, uv):
        return np.column_stack([(uv[:, 0] - self.x0) * self.sx, (uv[:, 1] - self.y0) * self.sy])


def full_to_norm(photo, uv, focal_ratio):
    """元画像 px → 正規化座標。focal_ratio = 焦点距離 ÷ 枠の幅。画素の中心は +0.5。"""
    cx, cy = photo.center
    f = photo.size * focal_ratio
    return np.column_stack([(uv[:, 0] - cx) / f, -(uv[:, 1] - cy) / f])


def norm_to_full(photo, xy, focal_ratio):
    cx, cy = photo.center
    f = photo.size * focal_ratio
    return np.column_stack([xy[:, 0] * f + cx, cy - xy[:, 1] * f])


def _tiff_exif(path):
    """TIFFに書かれたEXIFとGPSを読む(GDALの版によっては読めないため)"""
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
    out = {}
    try:
        with open(path, "rb") as f:
            h = f.read(8)
            en = {b"II": "<", b"MM": ">"}.get(h[:2])
            if en is None or struct.unpack(en + "H", h[2:4])[0] != 42:
                return out

            def ifd(pos):
                f.seek(pos)
                n = struct.unpack(en + "H", f.read(2))[0]
                q = {}
                raw = f.read(12 * n)
                for k in range(n):
                    tag, typ, cnt = struct.unpack(en + "HHI", raw[12 * k:12 * k + 8])
                    q[tag] = typ, cnt, raw[12 * k + 8:12 * k + 12]
                return q

            def value(v):
                typ, cnt, raw = v
                n = size.get(typ, 1) * cnt
                if n > 4:
                    f.seek(struct.unpack(en + "I", raw)[0])
                    raw = f.read(n)
                raw = raw[:n]
                if typ == 2:
                    return raw.split(b"\0")[0].decode("latin-1")
                if typ in (5, 10):
                    a = struct.unpack(en + ("II" if typ == 5 else "ii") * cnt, raw)
                    return " ".join(f"({x / y if y else 0:.9f})" for x, y in zip(a[::2], a[1::2]))
                c = {1: "B", 3: "H", 4: "I", 9: "i"}.get(typ)
                return " ".join(map(str, struct.unpack(en + c * cnt, raw))) if c else ""
            top = ifd(struct.unpack(en + "I", h[4:])[0])
            for ptr, names in ((34665, {41989: "FocalLengthIn35mmFilm"}),
                               (34853, {1: "GPSLatitudeRef", 2: "GPSLatitude", 3: "GPSLongitudeRef", 4: "GPSLongitude", 6: "GPSAltitude"})):
                if ptr in top:
                    q = ifd(int(value(top[ptr])))
                    for t, k in names.items():
                        if t in q:
                            out["EXIF_" + k] = value(q[t])
    except (OSError, struct.error, ValueError):
        pass
    return out
