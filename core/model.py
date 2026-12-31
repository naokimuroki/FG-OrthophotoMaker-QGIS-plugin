# -*- coding: utf-8 -*-
"""DSM とオルソ画像から、任意の角度で見た立体を描く。

斜め画像と同じ平行投影で描くので、画面に見えているとおりの向きと範囲で画像を出力できる。
地表を升目の並びとして奥から順に描き、手前の升目で上書きする(並べ替えがいらないため速い)。
"""
import re

import numpy as np
from osgeo import gdal
from scipy import ndimage as ndi

from .common import SfmError, silent

BACK = (22, 41, 36)


def _halve(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w].astype(np.float32)
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


class Model:
    def __init__(self, dsm, ortho=None, progress=silent):
        try:
            ds = gdal.Open(dsm)
        except RuntimeError as e:
            raise SfmError(f"DSMのファイルを開けませんでした。ファイルが移動または削除されていないかを確認してください：{dsm}\n{e}")
        g, b, self.wkt = ds.GetGeoTransform(), ds.GetRasterBand(1), ds.GetProjection()
        k = max(1.0, np.sqrt(ds.RasterXSize * ds.RasterYSize / 2.5e7))
        nx, ny = int(ds.RasterXSize / k), int(ds.RasterYSize / k)
        z = b.ReadAsArray(buf_xsize=nx, buf_ysize=ny).astype(np.float32)
        z[~np.isfinite(z) | (z == b.GetNoDataValue())] = np.nan
        if np.isfinite(z).sum() < 20:
            raise SfmError("DSMに有効な値がないため、3Dモデルを表示できません。DSMを作成し直してください。")
        self.xmin, self.ymax, self.res = g[0], g[3], g[1] * ds.RasterXSize / nx
        self.xmax, self.ymin = g[0] + g[1] * ds.RasterXSize, g[3] - g[1] * ds.RasterYSize
        self.lo, self.hi = [float(v) for v in (np.nanmin(z), np.nanmax(z))]
        self.p5, self.p95 = [float(v) for v in np.nanpercentile(z[::4, ::4] if z.size > 1e6 else z, [2, 98])]
        progress(40, "3Dモデルを準備しています")
        self.z = [z]
        while max(self.z[-1].shape) > 700:                    # 引いて見るときに使う、粗いもの
            self.z.append(_halve(self.z[-1]))
        self.rgb = None
        if ortho:
            self._texture(ortho, g, ds)
        progress(100, "3Dモデルを準備しています")

    def _texture(self, path, g, dsm):
        """DSMと同じ範囲のオルソ画像を、模様として読む"""
        try:
            ds = gdal.Open(path)
        except RuntimeError:
            return
        h = ds.GetGeoTransform()
        if ds.RasterCount < 3 and ds.RasterCount != 2 and ds.RasterCount != 1:
            return
        k = max(1.0, np.sqrt(ds.RasterXSize * ds.RasterYSize / 2.5e7))
        nx, ny = int(ds.RasterXSize / k), int(ds.RasterYSize / k)
        s = re.search(r"rgb=DN/([\d.]+)", ds.GetMetadataItem("TIFFTAG_IMAGEDESCRIPTION") or "")
        n = 3 if ds.RasterCount >= 3 else 1
        a = [ds.GetRasterBand(i + 1).ReadAsArray(buf_xsize=nx, buf_ysize=ny) for i in range(n)]
        if a[0].dtype != np.uint8:
            f = float(s[1]) if s else max(float(max(v.max() for v in a)) / 255, 1)
            a = [np.clip(v / f, 0, 255).astype(np.uint8) for v in a]
        a = np.stack(a if n == 3 else a * 3, -1)
        self.t0 = h[0], h[3], h[1] * ds.RasterXSize / nx
        self.rgb = [a]
        while max(self.rgb[-1].shape) > 700:
            self.rgb.append(_halve(self.rgb[-1]).astype(np.uint8))

    # ---------------------------------------------------------------- 描く
    @staticmethod
    def axes(az, tilt):
        """画面の右、上、手前の向き(東・北・高さ)"""
        a, t = np.radians(az), np.radians(tilt)
        f = np.array([np.sin(a), np.cos(a)])                  # 面が向いている方向 = 見ている人のいる方向
        c, s = np.cos(t), np.sin(t)
        return np.array([-f[1], f[0], 0]), np.array([-c * f[0], -c * f[1], s]), np.array([s * f[0], s * f[1], c])

    def _pick_z(self, X, Y, cell):
        """格子点の高さ。X: 列、Y: 行の座標"""
        k = 0
        while k + 1 < len(self.z) and self.res * 2 ** (k + 1) <= cell * 1.01:
            k += 1
        z, r = self.z[k], self.res * 2 ** k
        i, j = (X - self.xmin) / r - .5, (self.ymax - Y) / r - .5
        if cell > .9 * r:
            return z[np.ix_(np.clip(np.rint(j).astype(int), 0, z.shape[0] - 1), np.clip(np.rint(i).astype(int), 0, z.shape[1] - 1))]
        i, j = np.clip(i, 0, z.shape[1] - 1.001), np.clip(j, 0, z.shape[0] - 1.001)
        i0, j0 = i.astype(int), j.astype(int)
        fi, fj = (i - i0).astype(np.float32), (j - j0).astype(np.float32)[:, None]
        a = z[j0][:, i0] * (1 - fi) + z[j0][:, i0 + 1] * fi
        b = z[j0 + 1][:, i0] * (1 - fi) + z[j0 + 1][:, i0 + 1] * fi
        return a * (1 - fj) + b * fj

    def _pick_rgb(self, X, Y, cell):
        x0, y0, r = self.t0
        k = 0
        while k + 1 < len(self.rgb) and r * 2 ** (k + 1) <= cell * 1.01:
            k += 1
        a, r = self.rgb[k], r * 2 ** k
        i, j = ((X - x0) / r).astype(int), ((y0 - Y) / r).astype(int)
        c = a[np.ix_(np.clip(j, 0, a.shape[0] - 1), np.clip(i, 0, a.shape[1] - 1))]
        out = (i < 0) | (i >= a.shape[1])
        c[:, out] = 0
        c[(j < 0) | (j >= a.shape[0])] = 0
        return c

    def draw(self, az, tilt, pivot, mpp, W, H, mode="photo", most=1.6e6):
        """画面の中心に pivot(東, 北, 高さ)が来るように描く。mpp: 1画素の長さ(m)

        戻り値: 画像、画素ごとの地点の番号(なければ -1)、番号から地点を求める関数
        """
        img = np.empty((H * W, 3), np.uint8)
        img[:] = BACK
        idx = np.full(H * W, -1, np.int64)
        none = img.reshape(H, W, 3), idx.reshape(H, W), lambda k: np.zeros((0, 3))
        u, v, n = self.axes(az, tilt)
        c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
        right, back = u[:2], np.array([u[1], -u[0]])
        far = np.hypot(self.xmax - self.xmin, self.ymax - self.ymin) * 1.5
        d = [np.clip((q * H / 2 * mpp - s * (z - pivot[2])) / max(c, 1e-3), -far, far) for q in (-1, 1) for z in (self.lo, self.hi)]
        q = np.array([pivot[:2] + a * W / 2 * mpp * right + b * back for a in (-1, 1) for b in (min(d), max(d))])
        x0, x1 = max(q[:, 0].min(), self.xmin), min(q[:, 0].max(), self.xmax)
        y0, y1 = max(q[:, 1].min(), self.ymin), min(q[:, 1].max(), self.ymax)
        if x1 - x0 < self.res or y1 - y0 < self.res:
            return none
        cell = max(mpp * .7, np.sqrt((x1 - x0) * (y1 - y0) / most))
        X, Y = np.arange(x0 + cell / 2, x1, cell), np.arange(y1 - cell / 2, y0, -cell)
        if back[0] > 0:                                       # 奥から手前の順に並べる
            X = X[::-1]
        if back[1] < 0:
            Y = Y[::-1]
        if not len(X) or not len(Y):
            return none
        Z = self._pick_z(X, Y, cell)
        dx, dy, dz = (X - pivot[0]).astype(np.float32), (Y - pivot[1]).astype(np.float32)[:, None], Z - np.float32(pivot[2])
        px = W / 2 + (dx * u[0] + dy * u[1]) / mpp
        py = H / 2 - (dx * v[0] + dy * v[1] + dz * np.float32(v[2])) / mpp
        ok = np.isfinite(Z) & (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
        k = np.nonzero(ok.ravel())[0]
        if not len(k):
            return none
        a, b = px.ravel()[k].astype(np.int64), py.ravel()[k].astype(np.int64)
        m = min(int(np.ceil(cell / mpp)), 6)                  # 升目が画素より大きいときは、大きく描く
        for i in range(m):
            for j in range(m):
                p = np.minimum(b + j, H - 1) * W + np.minimum(a + i, W - 1)
                if i or j:
                    e = idx[p] < 0
                    idx[p[e]] = k[e]
                else:
                    idx[p] = k
        near = (dx * n[0] + dy * n[1] + dz * np.float32(n[2]))
        for ax in (0, 1):                                     # 急な所にできるすき間を、隣の升目との間を補って埋める
            A, B = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
            if ax:
                A, B = A[::-1], B[::-1]
            e = np.abs(py[A] - py[B])
            g = np.nonzero(((e > 1.4) & (ok[A] | ok[B]) & np.isfinite(e)).ravel())[0]
            if not len(g):
                continue
            f = [t.ravel()[g] for t in (px[A], py[A], near[A], px[B], py[B], near[B])]
            r = np.minimum(np.ceil(e.ravel()[g]), H).astype(int)
            if r.sum() > 3e6:
                r = np.maximum(r * 3e6 / r.sum(), 1).astype(int)
            w = np.repeat(np.arange(len(g)), r)
            t = ((np.arange(len(w)) - np.repeat(np.cumsum(r) - r, r) + .5) / r[w]).astype(np.float32)
            x, y, z = [f[i][w] + (f[i + 3][w] - f[i][w]) * t for i in range(3)]
            num = np.arange(ok.size).reshape(ok.shape)
            num = np.where(t < .5, num[A].ravel()[g][w], num[B].ravel()[g][w])
            h = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            p, z, num = y[h].astype(np.int64) * W + x[h].astype(np.int64), z[h], num[h]
            now = np.where(idx[p] >= 0, near.ravel()[idx[p]], -np.inf)
            h = z > now + .01 * mpp
            p, z, num = p[h], z[h], num[h]
            o = np.argsort(z, kind="stable")
            idx[p[o]] = num[o]
        q = idx.reshape(H, W)
        for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):     # 残った1画素の穴を埋める
            t = np.roll(q, sh, ax)
            q[:] = np.where((q < 0) & (t >= 0) & (np.roll(q, -sh, ax) >= 0), t, q)
        on = np.nonzero(idx >= 0)[0]
        w = idx[on]
        shade = None
        if mode != "photo" or self.rgb is None:
            sx, sy = np.sign(X[-1] - X[0]) or 1, np.sign(Y[-1] - Y[0]) or 1
            gy, gx = np.gradient(Z, cell) if min(Z.shape) > 1 else (Z * 0, Z * 0)
            gx, gy = gx * sx, gy * sy
            shade = np.nan_to_num(np.clip((1 + .6 * gx - .6 * gy) / np.sqrt(1 + gx ** 2 + gy ** 2) / 1.3, .1, 1), nan=.6).ravel()[w]
        if mode == "photo" and self.rgb is not None:
            col = self._pick_rgb(X, Y, cell).reshape(-1, 3)[w]
        elif mode == "height":
            t = np.clip((Z.ravel()[w] - self.p5) / max(self.p95 - self.p5, 1e-3), 0, 1)
            pos = [0, .25, .5, .75, 1]
            C = np.array([[52, 92, 170], [70, 170, 190], [240, 235, 170], [235, 150, 80], [190, 50, 50]], float)
            col = np.stack([np.interp(t, pos, C[:, i]) for i in range(3)], -1) * (.45 + .55 * shade[:, None])
        else:
            col = np.array([222, 216, 200]) * shade[:, None]
        img[on] = np.clip(col, 0, 255).astype(np.uint8)

        def world(k):
            k = np.asarray(k)
            j, i = np.divmod(k, len(X))
            return np.stack([X[i], Y[j], Z.ravel()[k]], -1).astype(float)
        return img.reshape(H, W, 3), q, world

    def slope(self):
        """最も目立つ斜面の地点の集まり。はっきりした斜面がなければ None"""
        z = self.z[-1]
        k = max(max(z.shape) // 250, 1)
        z, r = z[::k, ::k], self.res * 2 ** (len(self.z) - 1) * k
        ok = np.isfinite(z)
        s = max(z.shape) / 100                                # 樹木などの細かな起伏をならし、大きな斜面を見る
        w = ndi.gaussian_filter(ok.astype(np.float32), s)
        q = ndi.gaussian_filter(np.where(ok, z, 0).astype(np.float32), s) / np.maximum(w, 1e-3)
        gy, gx = np.gradient(q, r)
        t = np.hypot(gx, gy)
        ok &= w > .7
        if ok.sum() < 50:
            return None
        m = ok & (t > max(np.tan(np.radians(12)), np.percentile(t[ok], 60)))
        if m.sum() < 30:
            return None
        a = np.arctan2(-gx, gy)                               # 斜面の向いている方位
        h = np.bincount(((np.degrees(a[m]) % 360) // 10).astype(int), t[m], 36)
        c = np.radians(ndi.uniform_filter1d(h, 5, mode="wrap").argmax() * 10 + 5)
        lab, n = ndi.label(m & (np.cos(a - c) > .7), np.ones((3, 3)))
        if not n:
            return None
        j, i = np.nonzero(lab == ndi.sum(t, lab, range(1, n + 1)).argmax() + 1)
        if len(j) < 20:
            return None
        return np.stack([self.xmin + (i + .5) * r, self.ymax - (j + .5) * r, z[j, i]], -1).astype(float)

    def height(self, x, y):
        """地点の高さ。欠損は NaN"""
        z = self.z[0]
        i, j = ((np.asarray(x) - self.xmin) / self.res).astype(int), ((self.ymax - np.asarray(y)) / self.res).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < z.shape[1]) & (j < z.shape[0])
        return np.where(ok, z[np.clip(j, 0, z.shape[0] - 1), np.clip(i, 0, z.shape[1] - 1)], np.nan)


def facing(P):
    """地点の集まりに最もよく合う面の、向いている方位と角度(度)。樹木などの外れた高さの影響を抑える。"""
    m = np.median(P, 0)
    d = P - m
    w = np.ones(len(d))
    if np.linalg.eigh(np.cov(d.T))[1][2, 0] ** 2 < .01:       # ほぼ垂直な壁
        n = np.linalg.eigh(np.cov(d.T))[1][:, 0]
    else:
        A = np.column_stack([d[:, :2], np.ones(len(d))])
        for _ in range(15):
            s = np.linalg.lstsq(A * w[:, None], d[:, 2] * w, rcond=None)[0]
            e = np.abs(d[:, 2] - A @ s)
            w = 1 / np.sqrt(1 + (e / max(1.5 * np.median(e), 1e-3)) ** 2)
        n = np.array([-s[0], -s[1], 1.0])
        n /= np.linalg.norm(n)
    return float(np.degrees(np.arctan2(n[0], n[1])) % 360), float(np.degrees(np.arccos(np.clip(abs(n[2]), 0, 1))))
