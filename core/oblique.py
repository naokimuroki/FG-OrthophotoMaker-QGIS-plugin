# -*- coding: utf-8 -*-
"""DSM と写真 → 指定した角度の面へ投影した画像(斜面に正対した画像)。"""
import numpy as np
from osgeo import gdal
from scipy import ndimage as ndi

from . import product
from .common import SfmError, silent
from .geometry import drop


class Plane:
    """投影する面。u: 正面から見て右向き(水平)、v: 斜面を上る向き、n: 面から手前へ向かう向き。"""

    def __init__(self, a, b, top, angle):
        a, b, top = [np.asarray(p, float)[:2] for p in (a, b, top)]
        e = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        s = top - a - ((top - a) @ e) * e                   # 下端の線から上端へ向かう向き
        w = np.linalg.norm(s)
        if np.linalg.norm(b - a) < 1e-6 or w < 1e-6:
            raise SfmError("斜面の範囲を設定できません。下端の線から離れた位置に、上端の地点を指定してください。")
        d = s / w
        self.right, self.back, self.width = np.array([d[1], -d[0]]), d, w
        self.start = a if (b - a) @ self.right > 0 else b
        self.length = float(np.linalg.norm(b - a))
        self.tilt(angle)

    @classmethod
    def view(cls, center, azimuth, angle):
        """見る向きから作る面。azimuth: 面が向いている方位(度)、angle: 水平からの角度(度)"""
        p = cls.__new__(cls)
        a = np.radians(azimuth)
        p.back = -np.array([np.sin(a), np.cos(a)])
        p.right = np.array([p.back[1], -p.back[0]])
        p.start, p.width, p.length = np.asarray(center, float)[:2], 0.0, 0.0
        p.tilt(angle)
        return p

    def tilt(self, angle):
        self.angle = float(angle)
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        self.u = np.array([*self.right, 0.0])
        self.v = np.array([*(c * self.back), s])
        self.n = np.array([*(-s * self.back), c])

    def local(self, x, y):
        """下端の線に沿った距離と、線から奥への水平距離"""
        dx, dy = x - self.start[0], y - self.start[1]
        return dx * self.right[0] + dy * self.right[1], dx * self.back[0] + dy * self.back[1]

    @property
    def azimuth(self):
        """斜面が向いている方位(度、北から時計回り)"""
        return float(np.degrees(np.arctan2(-self.back[0], -self.back[1])) % 360)


def read_dsm(path, plane, window=None, pad=3.0):
    """指定した範囲のDSMを読む。戻り値: 高さ、格子(地図座標)、範囲内か

    window: 投影する面の上での範囲 (左, 右, 下, 上)。高さ0を基準とする。None なら、下端の線と上端の地点で決めた範囲
    """
    ds = gdal.Open(path)
    if ds is None:
        raise SfmError(f"DSMのファイルを開けませんでした。ファイルが移動または削除されていないかを確認してください：{path}")
    g = ds.GetGeoTransform()
    r, band = g[1], ds.GetRasterBand(1)
    nd = band.GetNoDataValue()
    if window is None:
        q = np.array([plane.start + i * plane.length * plane.right + j * plane.width * plane.back
                      for i in (0, 1) for j in (0, 1)])
    else:
        # 高さの範囲から、画面に写りうる地点の範囲を求める
        k = max(ds.RasterXSize, ds.RasterYSize) / 1000
        t = band.ReadAsArray(buf_xsize=max(int(ds.RasterXSize / max(k, 1)), 1), buf_ysize=max(int(ds.RasterYSize / max(k, 1)), 1))
        t = t[np.isfinite(t) & (t != nd)]
        if not t.size:
            raise SfmError("指定した範囲にDSMがありません。DSMが作成されている範囲の中で、斜面の範囲を指定し直してください。")
        c, s = np.cos(np.radians(plane.angle)), np.sin(np.radians(plane.angle))
        far = np.hypot(ds.RasterXSize, ds.RasterYSize) * r
        d = np.clip([(v - s * z) / max(c, 1e-3) for v in window[2:] for z in (t.min() - 1, t.max() + 1)], -far, far)
        q = np.array([plane.start + u * plane.right + v * plane.back for u in window[:2] for v in (d.min(), d.max())])
    c0, c1 = [int((v - g[0]) / r) for v in (q[:, 0].min() - pad, q[:, 0].max() + pad)]
    r0, r1 = [int((g[3] - v) / r) for v in (q[:, 1].max() + pad, q[:, 1].min() - pad)]
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1 + 1, ds.RasterXSize), min(r1 + 1, ds.RasterYSize)
    if c1 - c0 < 5 or r1 - r0 < 5:
        raise SfmError("指定した範囲にDSMがありません。DSMが作成されている範囲の中で、斜面の範囲を指定し直してください。")
    z = band.ReadAsArray(c0, r0, c1 - c0, r1 - r0).astype(np.float32)
    z[~np.isfinite(z) | (z == nd)] = np.nan
    grid = product.Grid(g[0] + c0 * r, g[3] - r0 * r, r, c1 - c0, r1 - r0)
    a, b = plane.local(*grid.rows(0, grid.ny))
    if window is None:
        inside = (a >= 0) & (a <= plane.length) & (b >= 0) & (b <= plane.width)
        if np.isfinite(z[inside]).mean() < .2:
            raise SfmError("指定した範囲の大部分で、DSMが欠損しています。別の範囲を指定するか、DSMを作成し直してください。")
    else:
        v = c * b + s * np.nan_to_num(z, nan=-1e6)
        m = 3 * r
        inside = (a > window[0] - m) & (a < window[1] + m) & (v > window[2] - m) & (v < window[3] + m)
        if np.isfinite(z[inside]).sum() < 20:
            raise SfmError("指定した範囲にDSMがありません。DSMが作成されている範囲の中で、斜面の範囲を指定し直してください。")
    return z, grid, inside


def fit_angle(z, grid, inside, plane):
    """範囲内のDSMに最もよく合う面の角度(度)。樹木や電柱などの外れた高さの影響を抑える。"""
    a, b = plane.local(*grid.rows(0, grid.ny))
    ok = inside & np.isfinite(z)
    A = np.column_stack([b[ok], a[ok], np.ones(ok.sum())])
    A, h = A[::max(len(A) // 200000, 1)], z[ok][::max(len(A) // 200000, 1)]
    w = np.ones(len(h))
    for _ in range(15):
        s = np.linalg.lstsq(A * w[:, None], h * w, rcond=None)[0]
        e = np.abs(h - A @ s)
        w = 1 / np.sqrt(1 + (e / max(1.5 * np.median(e), 1e-3)) ** 2)
    return float(np.degrees(np.arctan(s[0])))


def _ceiling(z, grid, plane, base, u0, v0, nx, ny, cell):
    """面を升目に分け、升目ごとに、地表が最も手前へ出ている位置を求める。面をたどり始める位置に使う。"""
    X, Y = grid.rows(0, grid.ny)
    P = np.stack([X - base[0], Y - base[1], z - base[2]], -1).astype(np.float32)
    Q = np.stack([P @ plane.u.astype(np.float32), P @ plane.v.astype(np.float32), P @ plane.n.astype(np.float32)], -1)
    ok = np.isfinite(z)
    top = np.full((ny + 2) * (nx + 2), -np.inf, np.float32)

    def put(q):
        i, j = ((q[:, 0] - u0) / cell).astype(np.int64) + 1, ((q[:, 1] - v0) / cell).astype(np.int64) + 1
        k = (i >= 0) & (i < nx + 2) & (j >= 0) & (j < ny + 2)
        np.maximum.at(top, j[k] * (nx + 2) + i[k], q[k, 2])
    put(Q[ok])
    for a, b, m in ((Q[:, :-1], Q[:, 1:], ok[:, :-1] & ok[:, 1:]), (Q[:-1], Q[1:], ok[:-1] & ok[1:])):
        a, b = a[m], b[m]
        n = np.ceil(np.abs(b[:, :2] - a[:, :2]).max(1) / cell).astype(int)
        k = np.nonzero(n > 1)[0]                          # 急な所は、升目が飛ばないように間を補う
        if len(k):
            n = np.minimum(n[k], 400)
            f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
            put(a[np.repeat(k, n)] + (b - a)[np.repeat(k, n)] * f[:, None].astype(np.float32))
    return ndi.maximum_filter(top.reshape(ny + 2, nx + 2), 3)


def _surface(zf, grid, plane, base, U, V, start, t0, step):
    """面の手前から奥へたどり、最初に地表と交わる位置(面からの距離)を求める。start: たどり始める位置"""
    out = np.full(U.size, np.nan, np.float32)
    act = np.nonzero(np.isfinite(start.ravel()))[0]
    P = base + U.ravel()[act, None] * plane.u + V.ravel()[act, None] * plane.v

    def gap(P, t):
        X = P + t[:, None] * plane.n
        h = ndi.map_coordinates(zf, [(grid.ymax - X[:, 1]) / grid.res - .5, (X[:, 0] - grid.xmin) / grid.res - .5],
                                order=1, mode="constant", cval=-1e6, output=np.float32)
        return X[:, 2] - h
    t = start.ravel()[act].astype(float) + step
    prev = gap(P, t)
    while len(act):
        now = gap(P, t - step)
        hit = (prev > 0) & (now <= 0)
        if hit.any():
            f = t[hit] - step * prev[hit] / np.maximum(prev[hit] - now[hit], 1e-9)
            # 欠損との境では、交点の高さが地表と一致しない
            good = np.abs(gap(P[hit], f)) <= max(3 * step, 3 * grid.res)
            out[act[hit]] = np.where(good, f, np.nan)
        t -= step
        k = ~hit & (t > t0)
        act, P, t, prev = act[k], P[k], t[k], now[k]
    return out.reshape(U.shape)


def _visible(P, C, zf, grid, top, tol):
    """地点から撮影位置までの間に、地表や樹木などの遮るものがないか"""
    d = C - P
    f = np.clip((top - P[..., 2]) / np.maximum(d[..., 2], 1e-6), 0, 1)
    ok = np.ones(P.shape[:-1], bool)
    n = 40
    for k in range(1, n + 1):
        X = P + (f * (k / n) ** 1.5)[..., None] * d
        h = ndi.map_coordinates(zf, [(grid.ymax - X[..., 1]) / grid.res - .5, (X[..., 0] - grid.xmin) / grid.res - .5],
                                order=1, mode="constant", cval=-1e6, output=np.float32)
        ok &= X[..., 2] > h - tol
    return ok


def render(cams, origin, scale, dsm_path, plane, res, path, angle=None, balance=True, margin=.015, color=True, meta=None,
           progress=silent, window=None, region=None, ex=None):
    """指定した面へ写真を投影する。

    angle: None のときは、DSM に合う角度を求める
    window: 面の上での範囲 (左, 右, 下, 上)。region: 対象を限る範囲(下端の線と上端の地点で決めた Plane)
    ex: 温度などの追加のバンドの出力のしかた
    """
    if window is not None:
        angle = plane.angle
    z, grid, inside = read_dsm(dsm_path, region or plane, window)
    if angle is None:
        angle = fit_angle(z, grid, inside, plane)
        if angle < 0:
            raise SfmError("指定した上端の地点が、下端の線より低い位置にあります。下端と上端を逆に指定していないかを確認してください。")
    plane.tilt(angle)
    zf = np.where(inside, z, np.nan)
    X, Y = grid.rows(0, grid.ny)
    ok = np.isfinite(zf)
    base = np.array([*plane.start, float(np.median(z[ok])) if window is None else 0.0])
    Q = np.column_stack([X[ok], Y[ok], zf[ok]]) - base
    u, v, t = Q @ plane.u, Q @ plane.v, Q @ plane.n
    if window is not None:
        u0, u1, v0, v1 = window
    else:
        v0, v1 = np.percentile(v, [.05, 99.95])
        u0, u1 = (0.0, plane.length) if region is None else np.percentile(u, [.05, 99.95])
    t0 = float(t.min()) - 2 * grid.res
    nx, ny = int(np.ceil((u1 - u0) / res)), int(np.ceil((v1 - v0) / res))
    if nx * ny > 1e8:
        raise SfmError(f"出力する画像が大きすぎるため、処理できません（{nx}×{ny} 画素）。解像度の値を大きくしてください。")
    og = product.Grid(0.0, ny * res, res, nx, ny)
    solid = np.where(np.isfinite(zf), zf, -1e6).astype(np.float32)
    around = np.where(np.isfinite(z), z, -1e6).astype(np.float32)
    top = float(np.nanmax(z))
    nb = 3 if color or ex else 1
    acc, ws = np.zeros((ny, nx, nb), np.float32), np.zeros((ny, nx), np.float32)
    seen = np.zeros((ny, nx), bool)
    if ex:
        val, best = np.zeros((ny, nx, ex["n"]), np.float32), np.zeros((ny, nx, ex["n"]), np.float32)
    k = scale
    loc = product.Grid(grid.xmin - origin[0], grid.ymax - origin[1], grid.res, grid.nx, grid.ny)
    full = product.fill_far(z)
    # 範囲が写っている写真だけを使う
    mid = Q[np.linspace(0, len(Q) - 1, 400).astype(int)] + base
    aim = mid[len(mid) // 2] if window is None else np.median(mid, 0)

    def project(c, P):
        x, y = (P[..., 0] - origin[0]) / k, (P[..., 1] - origin[1]) / k
        return c.world_to_full(x, y, P[..., 2] - drop(np.stack([x, y], -1)))
    use = [c for c in cams if c.inside(*project(c, mid), margin).any()]
    if not use:
        raise SfmError("指定した範囲が写っている写真がありません。範囲を指定し直してください。")
    gains = product._balance(use, full, loc, loc, margin, k) if balance and len(use) > 1 else [(1, 0)] * len(use)
    T = 512

    def ground(r, e, t):
        U, V = np.meshgrid(u0 + (np.arange(nx) + .5) * res, v0 + (ny - np.arange(r, e) - .5) * res)
        return base + U[..., None] * plane.u + V[..., None] * plane.v + np.nan_to_num(t)[..., None] * plane.n
    tiles = [(r, min(r + T, ny)) for r in range(0, ny, T)]
    cell = max(1.5 * grid.res, 2 * res)
    ceil = _ceiling(zf, grid, plane, base, u0, v0, int((u1 - u0) / cell) + 1, int((v1 - v0) / cell) + 1, cell)
    pts = []
    for q, (r, e) in enumerate(tiles):
        U, V = np.meshgrid(u0 + (np.arange(nx) + .5) * res, v0 + (ny - np.arange(r, e) - .5) * res)
        s = ceil[((V - v0) / cell).astype(int) + 1, ((U - u0) / cell).astype(int) + 1]
        pts.append(_surface(solid, grid, plane, base, U, V, s, t0, max(grid.res * .5, min(res, 2 * grid.res))))
        progress(30 * (q + 1) / len(tiles), "投影する面と地表の交点を求めています")
    cnt = 0
    for q, (c, (g, o)) in enumerate(zip(use, gains)):
        C = np.array([c.C[0] * k + origin[0], c.C[1] * k + origin[1], c.C[2]])
        a, b, cc, d = c.photo.frame
        x0, y0 = max(int(a), 0), max(int(b), 0)
        w, h = min(int(cc), c.photo.width) - x0, min(int(d), c.photo.height) - y0
        s = min(1.0, max(np.linalg.norm(C - aim) / c.f / res * 1.3, .05))
        ow, oh = max(int(w * s), 8), max(int(h * s), 8)
        img = None
        for (r, e), t in zip(tiles, pts):
            P, good = ground(r, e, t), np.isfinite(t)
            u, vv = project(c, P)
            D = C - P
            L = np.linalg.norm(D, axis=-1)
            face = (D @ plane.n) / L                         # 面を正面から見ているほど1に近い
            ok = good & c.inside(u, vv, margin) & (face > .1)
            if not ok.any():
                continue
            m = 4
            vis = _visible(P[::m, ::m], C, around, grid, top, max(.3, 3 * grid.res))
            vis = np.kron(vis, np.ones((m, m), bool))[:e - r, :nx]
            ok &= vis
            if not ok.any():
                continue
            if img is None:
                img = c.photo.read(x0, y0, w, h, ow, oh, nb == 3)
                im4 = c.photo.read_extra(x0, y0, w, h, ow, oh) if ex and c.photo.extra else None
                cnt += 1
            rad = np.maximum(np.abs(u - c.cx), np.abs(vv - c.cy)) / (c.photo.size / 2)
            wt = np.where(ok, (face / L * np.median(c.C[2])) ** 8 * np.clip((1 - rad) / .15, .01, 1), 0).astype(np.float32)
            co = [np.where(ok, (vv - y0) * oh / h - .5, 0), np.where(ok, (u - x0) * ow / w - .5, 0)]
            for n in range(nb):
                acc[r:e, :, n] += (ndi.map_coordinates(img[..., n], co, order=1, mode="nearest", output=np.float32) * g + o) * wt
            if im4 is not None:
                product.sample_extra(im4, ok, co, wt, best[r:e], val[r:e])
            ws[r:e] += wt
            seen[r:e] |= ok
        progress(30 + 65 * (q + 1) / len(use), f"写真を投影しています（{q + 1}/{len(use)} 枚）")
    if not seen.any():
        raise SfmError("指定した角度では、写真に写っている箇所がありません。角度を小さくするか、範囲を指定し直してください。")
    out = [acc[..., n] / np.maximum(ws, 1e-30) for n in range(nb)]
    out = product.with_extra(out, val, seen, ex) if ex else \
        [np.where(seen, np.clip(np.rint(a), 1, 255), 0).astype(np.uint8) for a in out]
    alpha = np.where(seen, 255, 0).astype(np.uint8)
    product.write(path, out, og, (0, 0), "", None, {**(meta or {}), **product.extra_meta(ex)}, alpha)
    progress(100, "計算が完了しました")
    return dict(angle=plane.angle, azimuth=plane.azimuth, length=nx * res, height=ny * res, photos=cnt,
                filled=float(seen.mean()), nx=nx, ny=ny,
                extra=product.extra_check(ex, out, alpha, [c.photo for c in use]))
