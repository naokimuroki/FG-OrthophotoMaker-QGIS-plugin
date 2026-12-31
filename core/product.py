# -*- coding: utf-8 -*-
"""点群 → DSM、DSM と写真 → オルソ画像。"""
import os
import re
import tempfile

import numpy as np
from osgeo import gdal
from scipy import ndimage as ndi

from .common import silent
from .geometry import drop


class Grid:
    """北が上の格子。原点は左上。座標は計算用の局所座標(地図座標 − 原点)。"""

    def __init__(self, xmin, ymax, res, nx, ny):
        self.xmin, self.ymax, self.res, self.nx, self.ny = xmin, ymax, res, nx, ny

    @classmethod
    def around(cls, box, res, origin=(0, 0)):
        """地図座標で res の倍数にそろえる"""
        x0 = np.floor((box[0] + origin[0]) / res) * res - origin[0]
        y1 = np.ceil((box[3] + origin[1]) / res) * res - origin[1]
        return cls(x0, y1, res, int(np.ceil((box[2] - x0) / res)), int(np.ceil((y1 - box[1]) / res)))

    def cell(self, x, y):
        return np.floor((x - self.xmin) / self.res).astype(np.int64), \
            np.floor((self.ymax - y) / self.res).astype(np.int64)

    def rows(self, a, b):
        x = self.xmin + (np.arange(self.nx) + .5) * self.res
        y = self.ymax - (np.arange(a, b) + .5) * self.res
        return np.broadcast_to(x, (b - a, self.nx)), np.broadcast_to(y[:, None], (b - a, self.nx))


class Layer:
    """1組の写真から求めた高さ。値のある範囲だけを持ち、写真が多いときのメモリを抑える。"""

    def __init__(self, P, w, grid):
        i, j = grid.cell(P[:, 0], P[:, 1])
        ok = (i >= 0) & (i < grid.nx) & (j >= 0) & (j < grid.ny)
        i, j, w, z = i[ok], j[ok], w[ok], P[ok, 2]
        self.r0, self.c0 = (int(j.min()), int(i.min())) if len(i) else (0, 0)
        h, n = (int(j.max()) - self.r0 + 1, int(i.max()) - self.c0 + 1) if len(i) else (1, 1)
        k = (j - self.r0) * n + i - self.c0
        sw = np.bincount(k, w, h * n)
        sz = np.bincount(k, w * z, h * n)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.z = np.where(sw > 0, sz / sw, np.nan).reshape(h, n).astype(np.float32)

    def window(self, r0, r1, c0, c1):
        """格子の一部。重ならなければ None"""
        h, n = self.z.shape
        a, b = max(r0, self.r0), min(r1, self.r0 + h)
        c, d = max(c0, self.c0), min(c1, self.c0 + n)
        if a >= b or c >= d:
            return None
        out = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
        out[a - r0:b - r0, c - c0:d - c0] = self.z[a - self.r0:b - self.r0, c - self.c0:d - self.c0]
        return out


def fuse(layers, grid, unit=0.0, progress=silent):
    """組ごとの高さの中央値。組同士の差(検査用)も返す。

    unit: 1画素の照合の誤差にあたる高さ(m)。組によって高さが大きく食い違う所(海・影・雲などの偽の対応)は採用しない。
    """
    T = 256
    out = np.full((grid.ny, grid.nx), np.nan, np.float32)
    tiles = [(a, b) for a in range(0, grid.ny, T) for b in range(0, grid.nx, T)]

    def stack(a, b):
        s = [v.window(a, min(a + T, grid.ny), b, min(b + T, grid.nx)) for v in layers]
        s = [v for v in s if v is not None]
        return np.stack(s) if s else None
    d = []
    for a, b in tiles[::max(len(tiles) // 60, 1)]:
        s = stack(a, b)
        if s is not None and len(s) > 1:
            s = np.sort(s, 0)
            t = (s[1:] - s[:-1])[:, ::3, ::3]
            d.append(t[np.isfinite(t)])
    d = np.concatenate(d) if d else np.zeros(0)
    lim = max(8 * np.median(d), 4 * unit, 1e-6) if len(d) > 100 else np.inf
    dev = []
    for q, (a, b) in enumerate(tiles):
        s = stack(a, b)
        if s is None:
            continue
        cnt = np.isfinite(s).sum(0)
        t = np.sort(s, 0)                                  # NaN は末尾
        lo = np.take_along_axis(t, (np.maximum(cnt - 1, 0) // 2)[None], 0)[0]
        hi = np.take_along_axis(t, (cnt // 2).clip(0, len(s) - 1)[None], 0)[0]
        m = np.where(cnt > 0, np.where(cnt % 2 == 1, lo, (lo + hi) / 2), np.nan)
        e = np.abs(s - m)
        near = e <= lim
        n = near.sum(0)
        # 中央値に近い値だけを平均し、組ごとの細かいばらつきを減らす
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(near, s, 0).sum(0) / n
        z = np.where((n > 0) & ~((cnt >= 2) & (n < np.maximum(2, cnt * .5))), z, np.nan)
        out[a:a + T, b:b + T] = z
        k = cnt >= 2
        if k.any():
            # 任意の2組の差(先頭と末尾ではなく、隣り合わない組の代表として最初の2つ)
            i = np.argsort(~np.isfinite(s), 0, kind="stable")[:2]
            p = np.take_along_axis(s, i, 0)
            dev.append(np.abs(p[0] - p[1])[k][::5])
        progress(100 * q / len(tiles))
    return out, (np.concatenate(dev) if dev else np.zeros(0))


def despike(z, size=9, k=5.0):
    """まわりと比べて飛び離れた高さを除く。"""
    ok = np.isfinite(z)
    if not ok.any():
        return z
    # まばらにしか求まっていない所(海など)は、偽の対応とみなす
    z = np.where(ndi.uniform_filter(ok.astype(np.float32), 13, mode="nearest") > .45, z, np.nan)
    ok = np.isfinite(z)
    f = fill_far(z)
    med = ndi.median_filter(f, size)
    r = np.abs(f - med)
    mad = ndi.uniform_filter(np.where(ok, r, 0), size * 5) / np.maximum(ndi.uniform_filter(ok.astype(np.float32), size * 5), .02)
    return np.where(ok & (r < k * mad + 1e-3 * np.nanstd(z) + 1e-6), z, np.nan).astype(np.float32)


def fill_far(z):
    """空白をすべて滑らかに埋める(オルソ用)。粗い格子の値から順に補う。"""
    ok = np.isfinite(z)
    if ok.all():
        return z.astype(np.float32)
    # 桁落ちを避けて平均を引き、メモリを抑えるため単精度で計算する
    mean = float(z[ok].mean()) if ok.any() else 0.0
    lv = [(np.where(ok, z - mean, 0).astype(np.float32), ok.astype(np.float32))]
    while max(lv[-1][0].shape) > 1:
        v, w = lv[-1]
        v = np.pad(v, ((0, v.shape[0] % 2), (0, v.shape[1] % 2)))
        w = np.pad(w, ((0, w.shape[0] % 2), (0, w.shape[1] % 2)))
        s = lambda a: a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]
        sw = s(w)
        lv.append((np.where(sw > 0, s(v * w) / np.maximum(sw, 1e-12), 0), np.minimum(sw, 1)))
    cur = lv[-1][0]
    for v, w in lv[-2::-1]:
        H, W = v.shape
        y = np.clip((np.arange(H) + .5) / 2 - .5, 0, cur.shape[0] - 1)
        x = np.clip((np.arange(W) + .5) / 2 - .5, 0, cur.shape[1] - 1)
        i, j = np.minimum(y.astype(int), max(cur.shape[0] - 2, 0)), np.minimum(x.astype(int), max(cur.shape[1] - 2, 0))
        fy, fx = (y - i)[:, None].astype(np.float32), (x - j)[None].astype(np.float32)
        i1, j1 = np.minimum(i + 1, cur.shape[0] - 1), np.minimum(j + 1, cur.shape[1] - 1)
        t = cur[:, j] * (1 - fx) + cur[:, j1] * fx
        up = t[i] * (1 - fy) + t[i1] * fy
        cur = np.where(w > 0, v * np.minimum(w, 1) + up * (1 - np.minimum(w, 1)), up)
    return (cur + mean).astype(np.float32)


def fill_small(z, dist):
    """dist セル以内の空白だけを埋める。外周は広げない。"""
    ok = np.isfinite(z)
    r = max(int(dist), 1)
    p = np.pad(ok, r)
    closed = ndi.distance_transform_edt(~p) <= r
    closed = (ndi.distance_transform_edt(closed) > r)[r:-r, r:-r]
    return np.where(ok | closed, np.where(ok, z, fill_far(z)), np.nan).astype(np.float32)


def write(path, arrays, grid, origin, wkt, nodata, meta, alpha=False):
    n = len(arrays) + int(alpha is not False)
    t = {"f": gdal.GDT_Float32, "H": gdal.GDT_UInt16}.get(arrays[0].dtype.char, gdal.GDT_Byte)
    more = alpha is not False and len(arrays) > 3       # 温度などのバンドを含むか
    opt = ["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"]
    if t == gdal.GDT_Float32:
        opt += ["PREDICTOR=3"]
    if alpha is not False:
        opt += ["PHOTOMETRIC=" + ("RGB" if len(arrays) >= 3 else "MINISBLACK")]
        if not more:                                    # ALPHA=YES は4番目のバンドを透過にするので、温度があるときは使わない
            opt += ["ALPHA=YES"]
    ds = gdal.GetDriverByName("GTiff").Create(path, grid.nx, grid.ny, n, t, opt)
    ds.SetGeoTransform((grid.xmin + origin[0], grid.res, 0, grid.ymax + origin[1], 0, -grid.res))
    if wkt:
        ds.SetProjection(wkt)
    ds.SetMetadata(meta)
    if more:
        for i in range(4, len(arrays) + 1):
            ds.GetRasterBand(i).SetColorInterpretation(gdal.GCI_Undefined)
            ds.GetRasterBand(i).SetDescription(meta.get("BAND4", "") if i == 4 else f"band{i}")
        ds.GetRasterBand(n).SetColorInterpretation(gdal.GCI_AlphaBand)
    for i, a in enumerate(arrays):
        b = ds.GetRasterBand(i + 1)
        if nodata is not None:
            b.SetNoDataValue(nodata)
            a = np.where(np.isfinite(a), a, nodata)
        b.WriteArray(a)
    if alpha is not False:
        b = ds.GetRasterBand(n)
        if not more:
            b.SetColorInterpretation(gdal.GCI_AlphaBand)
        b.WriteArray(alpha if t == gdal.GDT_Byte else alpha.astype(np.uint16) * 257)
    ds.FlushCache()
    ds.BuildOverviews("NEAREST" if more else "AVERAGE", [k for k in (2, 4, 8, 16, 32) if max(grid.nx, grid.ny) / k > 200])
    ds = None


def extra_info(photos):
    """追加のバンド(温度など)の出力のしかた。どの写真にもなければ None"""
    q = [p for p in photos if p.extra]
    if not q:
        return None
    n = min(len(p.extra) for p in q)
    s = {p.scale for p in q}
    s = s.pop() if len(s) == 1 and None not in s else 256.0
    p = q[0]
    note = re.sub(r"rgb=DN/\d+", "", p.note).strip() if len({x.celsius for x in q}) == 1 else ""
    if note and "bands=" not in note:
        note += " bands=R,G,B,T"
    return dict(n=n, scale=s, count=len(q), celsius=p.celsius if note else None, note=f"{note} rgb=DN/{s:g}" if note else "",
                name="temperature degC = DN*%g%+g, 0=nodata" % p.celsius if note and p.celsius else "band4")


def extra_meta(ex):
    return {"TIFFTAG_IMAGEDESCRIPTION": ex["note"], "BAND4": ex["name"]} if ex and ex["note"] else {"BAND4": ex["name"]} if ex else {}


def extra_check(ex, bands, alpha, photos):
    """出力した追加のバンドの値が、元の写真の値の範囲に収まっているかを確かめるための集計"""
    if not ex:
        return None
    lo, hi = np.inf, -np.inf
    for p in photos:
        if p.extra:
            a = p.read_extra(0, 0, p.width, p.height, p.width, p.height)[..., 0]
            if np.isfinite(a).any():
                lo, hi = min(lo, float(np.nanmin(a))), max(hi, float(np.nanmax(a)))
    b = bands[-ex["n"]]
    v = b[b > 0]
    return dict(count=ex["count"], celsius=ex["celsius"], source=(lo, hi), out=(float(v.min()), float(v.max())) if v.size else None,
                share=float(v.size / max((alpha > 0).sum(), 1)))


def sample_extra(img, ok, co, wt, best, val):
    """追加のバンドは混ぜずに、最も条件のよい1枚の写真の値を使う。補間は、周囲4画素すべてに値がある所だけで行う。"""
    for k in range(val.shape[-1]):
        a = img[..., k]
        m = np.isfinite(a)
        if not m.any():
            continue
        s = ndi.map_coordinates(np.where(m, a, 0), co, order=1, mode="nearest", output=np.float32)
        g = ndi.map_coordinates(m.astype(np.float32), co, order=1, mode="nearest", output=np.float32)
        use = ok & (g > .9999) & (wt > best[..., k])
        val[..., k][use] = s[use]
        best[..., k][use] = wt[use]


def with_extra(rgb, val, use, ex):
    """可視光(0〜255)と追加のバンドを、16ビットの配列の並びにする"""
    top = 255 * ex["scale"]
    out = [np.where(use, np.clip(np.rint(a * ex["scale"]), 1, top), 0).astype(np.uint16) for a in rgb]
    return out + [np.where(use, np.clip(np.rint(val[..., k]), 0, 65535), 0).astype(np.uint16) for k in range(ex["n"])]


def _heights(dsm, dg, X, Y, k):
    """局所直交座標での高さ。DSM(標高)から地球の丸みのぶんを引く。"""
    z = ndi.map_coordinates(dsm, [(dg.ymax - Y) / dg.res - .5, (X - dg.xmin) / dg.res - .5], order=1, mode="nearest")
    return z - drop(np.stack([X, Y], -1) / k)


def orthophoto(cams, dsm, dg, grid, margin, single, balance, color, k=1.0, near=None, progress=silent, ex=None):
    """写真ごとに正射変換し、真下に近い写真を優先してなめらかにつなぐ。

    single: 1枚にしか写っていない範囲も出すか
    near: 高さが求まった所の近くか(DSMの格子)。遠い所は位置が大きくずれるので出さない
    """
    nb = 3 if color or ex else 1
    gains = _balance(cams, dsm, dg, grid, margin, k) if balance else [(1, 0)] * len(cams)
    n = grid.ny * grid.nx
    tmp = tempfile.TemporaryDirectory(prefix="fgom_") if n > 2.5e7 else None

    def zeros(name, shape):
        """大きい出力では、途中の値を一時ファイルに置いてメモリを空ける"""
        if tmp is None:
            return np.zeros(shape, np.float32)
        return np.memmap(os.path.join(tmp.name, name), np.float32, "w+", shape=shape)
    acc, ws = zeros("a", (grid.ny, grid.nx, nb)), zeros("w", (grid.ny, grid.nx))
    cnt = np.zeros((grid.ny, grid.nx), np.uint8)
    if ex:
        val, best = [zeros(q, (grid.ny, grid.nx, ex["n"])) for q in "vb"]
    step = 256
    for q, (c, (g, o)) in enumerate(zip(cams, gains)):
        a, b, cc, d = c.photo.frame
        x0, y0 = max(int(a), 0), max(int(b), 0)
        w, h = min(int(cc), c.photo.width) - x0, min(int(d), c.photo.height) - y0
        # 出力より細かすぎる画像は先に縮小して、ざらつきを防ぐ
        gsd = (c.C[2] - float(np.nanmedian(dsm))) / c.f
        s = min(1.0, max(gsd / grid.res * 1.3, .05))
        ow, oh = max(int(w * s), 8), max(int(h * s), 8)
        img = c.photo.read(x0, y0, w, h, ow, oh, nb == 3)
        im4 = c.photo.read_extra(x0, y0, w, h, ow, oh) if ex and c.photo.extra else None
        sx, sy = ow / w, oh / h
        t = c.corners(float(np.nanmin(dsm))) * k
        r0 = max(int((grid.ymax - t[:, 1].max()) / grid.res) - 1, 0)
        r1 = min(int((grid.ymax - t[:, 1].min()) / grid.res) + 2, grid.ny)
        c0 = max(int((t[:, 0].min() - grid.xmin) / grid.res) - 1, 0)
        c1 = min(int((t[:, 0].max() - grid.xmin) / grid.res) + 2, grid.nx)
        if c0 >= c1:
            continue
        for r in range(r0, r1, step):
            e = min(r + step, r1)
            X, Y = [t[:, c0:c1] for t in grid.rows(r, e)]
            u, v = c.world_to_full(X / k, Y / k, _heights(dsm, dg, X, Y, k))
            ok = c.inside(u, v, margin)
            if ok.any():
                m = margin * c.photo.size
                rad = np.maximum(np.abs(u - c.cx), np.abs(v - c.cy)) / (c.photo.size / 2 - m)
                wt = np.where(ok, np.maximum(1 - rad, 1e-3) ** 6, 0).astype(np.float32)
                co = [np.where(ok, (v - y0) * sy - .5, 0), np.where(ok, (u - x0) * sx - .5, 0)]
                for n in range(nb):
                    t = ndi.map_coordinates(img[..., n], co, order=1, mode="nearest", output=np.float32)
                    acc[r:e, c0:c1, n] += (t * g + o) * wt
                if im4 is not None:
                    sample_extra(im4, ok, co, wt, best[r:e, c0:c1], val[r:e, c0:c1])
                ws[r:e, c0:c1] += wt
                cnt[r:e, c0:c1] += ok
            progress(100 * (q + (e - r0) / max(r1 - r0, 1)) / len(cams))
    out = [np.zeros((grid.ny, grid.nx), np.uint16 if ex else np.uint8) for _ in range(nb + (ex["n"] if ex else 0))]
    alpha = np.zeros((grid.ny, grid.nx), np.uint8)
    for r in range(0, grid.ny, 512):
        e = min(r + 512, grid.ny)
        w = np.array(ws[r:e])
        use = w > 0 if single else cnt[r:e] >= 2
        if near is not None and not single:
            X, Y = grid.rows(r, e)
            i, j = dg.cell(X, Y)
            use &= near[np.clip(j, 0, dg.ny - 1), np.clip(i, 0, dg.nx - 1)]
        t = [acc[r:e, :, n] / np.maximum(w, 1e-30) for n in range(nb)]
        if ex:
            t = with_extra(t, np.array(val[r:e]), use, ex)
        for n, a in enumerate(t):
            out[n][r:e] = a if ex else np.where(use, np.clip(np.rint(a), 1, 255), 0)
        alpha[r:e] = np.where(use, 255, 0)
    del acc, ws
    if ex:
        del val, best
    if tmp is not None:
        try:
            tmp.cleanup()
        except OSError:                          # Windows でファイルがまだ使われている場合。次の起動時までに消える
            pass
    return out, alpha


def _balance(cams, dsm, dg, grid, margin, sc):
    """重なる範囲の明るさが合うよう、写真ごとの倍率と加算値(÷100)を最小二乗で決める。"""
    n = max(grid.nx, grid.ny) / 400
    g = Grid(grid.xmin, grid.ymax, grid.res * max(n, 1), int(grid.nx / max(n, 1)) + 1, int(grid.ny / max(n, 1)) + 1)
    X, Y = g.rows(0, g.ny)
    Z = _heights(dsm, dg, X, Y, sc)
    v = []
    for c in cams:
        a = ndi.gaussian_filter(c.w.img.astype(np.float32), 3)
        u, w = c.world_to_full(X / sc, Y / sc, Z)
        ok = c.inside(u, w, margin)
        t = ndi.map_coordinates(a, [np.where(ok, (w - c.w.y0) * c.w.sy - .5, 0),
                                    np.where(ok, (u - c.w.x0) * c.w.sx - .5, 0)], order=1, mode="nearest")
        v.append(np.where(ok, t, np.nan))
    k = len(cams)
    A, b = [], []
    for i in range(k):
        for j in range(i + 1, k):
            m = np.isfinite(v[i]) & np.isfinite(v[j])
            c = m.sum()
            if c < 50:
                continue
            for p in (15, 50, 85):
                r = np.zeros(2 * k)
                r[2 * i], r[2 * i + 1] = np.percentile(v[i][m], p) / 100, 1
                r[2 * j], r[2 * j + 1] = -np.percentile(v[j][m], p) / 100, -1
                A.append(r * np.sqrt(c))
                b.append(0)
    s = np.sqrt(np.nanmean([np.isfinite(t).sum() for t in v]))
    for i in range(k):                              # 元の明るさから離れすぎないようにする
        r = np.zeros(2 * k)
        r[2 * i] = .3 * s
        A.append(r)
        b.append(.3 * s)
        r = np.zeros(2 * k)
        r[2 * i + 1] = .3 * s
        A.append(r)
        b.append(0)
    q = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0].reshape(k, 2)
    q /= max(np.median(q[:, 0]), .1)                # 差を小さくする計算だけでは、全体の明暗の幅が縮むので戻す
    med = np.median([np.nanmedian(t) for t in v if np.isfinite(t).any()])
    now = np.median([np.nanmedian(t) * q[i, 0] + 100 * q[i, 1] for i, t in enumerate(v) if np.isfinite(t).any()])
    f = np.clip(q[:, 0], .4, 2.5)
    return [(float(f[i]), float(100 * q[i, 1] + med - now)) for i in range(k)]
