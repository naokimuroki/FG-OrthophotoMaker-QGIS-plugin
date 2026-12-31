# -*- coding: utf-8 -*-
"""2枚の写真を平行化し、画素ごとの対応(視差)を求める。

粗い画像から細かい画像へ順に進み、各段階では前段の結果のまわりだけを探す。
対応の良さは正規化相互相関(明るさ・コントラストの違いに強い)、
滑らかさの条件は Semi-Global Matching (Hirschmüller 2008) による。
"""
import numpy as np
from scipy import ndimage as ndi

from .common import silent
from .geometry import distort, undistort

P1, P2 = .06, .45
WIN = 7


def _sweep(C, S, ys, shifts):
    """C[y] を順にたどり、滑らかさの条件を加えた値を S に足し込む。C, S: (行, 候補, 列)

    候補を行、画素を列に並べると、1行ぶんの画素をまとめて計算できて速い。
    """
    _, D, W = C.shape
    a, m = np.empty((D, W), np.float32), np.empty(W, np.float32)
    big = np.float32(9)
    for dx in shifts:
        L = np.full((D + 2, W), big, np.float32)
        L[1:-1] = 0
        q = np.full((D + 2, W), big, np.float32)
        for y in ys:
            p = L
            if dx > 0:
                p = q
                p[:, 1:] = L[:, :-1]
                p[1:-1, 0] = 0
            elif dx < 0:
                p = q
                p[:, :-1] = L[:, 1:]
                p[1:-1, -1] = 0
            np.minimum.reduce(p[1:-1], 0, out=m)
            np.minimum(p[:-2], p[2:], out=a)
            a += P1
            np.minimum(a, p[1:-1], out=a)
            np.minimum(a, m + P2, out=a)
            a -= m
            a += C[y]
            L[1:-1] = a
            S[y] += a


def _match(A, Am, B, Bm, d0, rad, sign):
    """d0 のまわり ±rad を探す。A(x) と B(x - sign*d) が対応する。視差・相関値を返す。"""
    H, W = A.shape
    x = np.arange(W, dtype=np.float32) - sign * d0
    i0 = np.floor(x).astype(np.int32)
    fr = (x - i0).astype(np.float32)
    D = 2 * rad + 1

    def box(v):
        return ndi.uniform_filter(v, WIN, mode="nearest")
    ma = box(A)
    va = np.maximum(box(A * A) - ma * ma, 0) + 2e-6
    C = np.ones((H, D, W), np.float32)
    row = (np.arange(H, dtype=np.int64) * W)[:, None]
    Bf, Bk = B.ravel(), Bm.ravel()
    for k in range(D):
        i = i0 - sign * (k - rad)
        ok = (i >= 0) & (i < W - 1)
        i = np.clip(i, 0, W - 2) + row
        b = Bf.take(i)
        b += (Bf.take(i + 1) - b) * fr
        ok &= Bk.take(i) & Am
        mb = box(b)
        vb = np.maximum(box(b * b) - mb * mb, 0) + 2e-6
        c = (box(A * b) - ma * mb) / np.sqrt(va * vb)
        C[:, k] = np.where(ok, np.clip(1 - c, 0, 1), 1)
    S = np.zeros_like(C)
    _sweep(C, S, range(H), (0, 1, -1))
    _sweep(C, S, range(H - 1, -1, -1), (0, 1, -1))
    T = np.ascontiguousarray(C.transpose(2, 1, 0))
    U = np.zeros_like(T)
    _sweep(T, U, range(W), (0,))
    _sweep(T, U, range(W - 1, -1, -1), (0,))
    S += U.transpose(2, 1, 0)
    k = S.argmin(1)
    kk = np.clip(k, 1, D - 2)[:, None]
    s0, sm, sp = [np.take_along_axis(S, kk + o, 1)[:, 0] for o in (0, -1, 1)]
    den = sm + sp - 2 * s0
    off = np.where(den > 1e-6, .5 * (sm - sp) / np.maximum(den, 1e-6), 0)
    ncc = 1 - np.take_along_axis(C, k[:, None], 1)[:, 0]
    edge = (k == 0) | (k == D - 1)
    d = d0 + (kk[:, 0] - rad) + np.clip(off, -.5, .5)
    d = np.where(edge, d0 + k - rad, d)
    return d.astype(np.float32), np.where(edge, ncc * .5, ncc)


def _tiles(A, Am, B, Bm, d0, rad, sign, rows, tick):
    """メモリを抑えるため、横長の帯に分けて計算する(上下に余白を付ける)。"""
    H = len(A)
    d, c = np.empty_like(d0), np.empty_like(d0)
    pad = 40
    for y in range(0, H, rows):
        a, b = max(y - pad, 0), min(y + rows + pad, H)
        r = _match(A[a:b], Am[a:b], B[a:b], Bm[a:b], d0[a:b], rad, sign)
        e = min(y + rows, H)
        d[y:e], c[y:e] = r[0][y - a:e - a], r[1][y - a:e - a]
        tick((e - y) / H)
    return d, c


def _half(v, m):
    h, w = v.shape[0] // 2 * 2, v.shape[1] // 2 * 2
    v, m = v[:h, :w], m[:h, :w]
    return ((v[::2, ::2] + v[1::2, ::2] + v[::2, 1::2] + v[1::2, 1::2]) / 4,
            m[::2, ::2] & m[1::2, ::2] & m[::2, 1::2] & m[1::2, 1::2])


def disparity(A, Am, B, Bm, span, progress=silent):
    """平行化済みの画像(0〜1)から視差を求める。span: 探す視差の幅(±px、原寸)。

    戻り値: 視差, 相関, 使えるか
    """
    pyr = [(A, Am, B, Bm)]
    while min(pyr[-1][0].shape) > 200 and len(pyr) < 5 and span / 2 ** (len(pyr) - 1) > 6:
        a, am = _half(*pyr[-1][:2])
        b, bm = _half(*pyr[-1][2:])
        pyr.append((a, am, b, bm))
    total = sum(4.0 ** -i for i in range(len(pyr))) * 2
    done = [0.0]
    dl = dr = None
    for lv in range(len(pyr) - 1, -1, -1):
        a, am, b, bm = pyr[lv]
        H, W = a.shape
        top = lv == len(pyr) - 1
        rad = max(int(np.ceil(span / 2 ** lv)) + 1, 4) if top else 4
        rows = max(int(9e7 / W / (2 * rad + 1) / 4), 60)

        def tick(f, lv=lv):
            done[0] += f * 4.0 ** -lv
            progress(100 * done[0] / total)
        out = []
        for ref, d in ((0, dl), (1, dr)):
            if ref and not lv and not top:
                break                    # 逆向きの照合は1段粗い結果で確かめる(時間を半分にする)
            if top:
                d0 = np.zeros((H, W), np.float32)
            else:
                d0 = _upsample(d, H, W)
            t = (a, am, b, bm, d0, rad, 1) if ref == 0 else (b, bm, a, am, d0, rad, -1)
            out.append(_tiles(*t, rows, tick))
        if len(out) == 1:
            dl, cl = out[0]
            dr = _upsample(dr, H, W)
            break
        (dl, cl), (dr, cr) = out
        if lv:
            dl, dr = [_clean(d, c, m) for d, c, m in ((dl, cl, am), (dr, cr, bm))]
    H, W = A.shape
    x = np.arange(W) - dl
    i = np.rint(x).astype(int)
    ok = (i >= 0) & (i < W) & Am
    i = np.clip(i, 0, W - 1)
    back = np.take_along_axis(dr, i, 1)
    ok &= (np.abs(back - dl) < 1.5) & (cl > .35) & np.take_along_axis(Bm, i, 1)
    # 模様のない所(海・影・雲)は対応が信用できない
    sd = np.sqrt(np.maximum(ndi.uniform_filter(A * A, 11) - ndi.uniform_filter(A, 11) ** 2, 0))
    ok &= sd > .012
    lab, n = ndi.label(ok)
    if n:
        ok &= (np.bincount(lab.ravel()) >= 60)[lab]
    return dl, cl, ok


def _clean(d, c, m):
    """次の段階の初期値にする前に、相関の低い所をまわりの値でならす。"""
    w = (np.clip(c - .3, 0, 1) * m + 1e-4).astype(np.float32)
    med = ndi.median_filter(d, 5)
    s = ndi.gaussian_filter(med * w, 3) / ndi.gaussian_filter(w, 3)
    return np.where((c > .5) & (np.abs(med - d) < 1.5), med, s).astype(np.float32)


def _upsample(d, H, W):
    y = np.clip((np.arange(H) + .5) / 2 - .5, 0, d.shape[0] - 1)
    x = np.clip((np.arange(W) + .5) / 2 - .5, 0, d.shape[1] - 1)
    i, j = np.minimum(y.astype(int), d.shape[0] - 2), np.minimum(x.astype(int), d.shape[1] - 2)
    fy, fx = (y - i)[:, None].astype(np.float32), (x - j)[None].astype(np.float32)
    r = d[:, j] * (1 - fx) + d[:, j + 1] * fx
    return (2 * (r[i] * (1 - fy) + r[i + 1] * fy)).astype(np.float32)


# ---------------------------------------------------------------- 写真の組
class Camera:
    """縮小画像と姿勢。地上座標 ⇔ 画素 を計算する。"""

    def __init__(self, R, C, intr, work, photo, focal_ratio):
        self.R, self.C, self.intr, self.photo, self.w = R, C, intr, photo, work
        self.f = photo.size * focal_ratio               # 元画像での焦点距離(px)
        self.cx, self.cy = photo.center
        a, b, c, d = photo.frame
        uv = np.array([[a, b], [c, b], [c, d], [a, d]])
        q = undistort(intr, np.column_stack([(uv[:, 0] - self.cx) / self.f, -(uv[:, 1] - self.cy) / self.f]))
        self.rmax = float((q ** 2).sum(1).max()) * 1.05

    def cam_to_full(self, x, y):
        """(歪みのない正規化座標) → 元画像 px"""
        x, y = np.asarray(x, float), np.asarray(y, float)
        with np.errstate(invalid="ignore"):
            far = ~(x * x + y * y <= self.rmax)          # 歪みの式は画面の外では折り返すので、使わない
        x, y = np.where(far, 0, x), np.where(far, 0, y)
        o = distort(self.intr, np.column_stack([np.broadcast_to(x, np.broadcast(x, y).shape).ravel(),
                                                np.broadcast_to(y, np.broadcast(x, y).shape).ravel()]))
        s = np.broadcast(x, y).shape
        return (np.where(far, -1e7, self.cx + o[:, 0].reshape(s) * self.f),
                np.where(far, -1e7, self.cy - o[:, 1].reshape(s) * self.f))

    def world_to_full(self, X, Y, Z):
        dx, dy, dz = X - self.C[0], Y - self.C[1], Z - self.C[2]
        R = self.R
        q = -(R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz)
        q = np.where(q > 1e-6, q, np.nan)
        return self.cam_to_full((R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz) / q,
                                (R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz) / q)

    def inside(self, u, v, margin):
        a, b, c, d = self.photo.frame
        m = margin * self.photo.size
        with np.errstate(invalid="ignore"):
            return (u > a + m) & (u < c - m) & (v > b + m) & (v < d - m)

    def corners(self, z, margin=0.0):
        """枠の四隅を高さ z の平面に落とした地上座標"""
        a, b, c, d = self.photo.frame
        m = margin * self.photo.size
        a, b, c, d = a + m, b + m, c - m, d - m
        uv = np.array([[a, b], [c, b], [c, d], [a, d]])
        q = undistort(self.intr, np.column_stack([(uv[:, 0] - self.cx) / self.f, -(uv[:, 1] - self.cy) / self.f]))
        q = np.column_stack([q, -np.ones(4)]) @ self.R
        return self.C[:2] + q[:, :2] / q[:, 2:] * (z - self.C[2])


def rectify(ca, cb, zlo, zhi, margin):
    """基線を x 軸にした共通の向きへ、2枚を描き直す。"""
    B = cb.C - ca.C
    base = np.linalg.norm(B)
    ex = B / base
    up = ca.R[2] + cb.R[2]
    ez = up - ex * (up @ ex)
    ez /= np.linalg.norm(ez)
    Rr = np.stack([ex, np.cross(ez, ex), ez])
    f = (ca.f * ca.w.sx + cb.f * cb.w.sx) / 2
    zm = (zlo + zhi) / 2
    h = ca.C[2] - zm

    def shift(x, y):
        """高さ zm の水平面が作る視差。真下の写真ではほぼ一定、傾いた写真では場所によって変わる"""
        return f * base / h * np.maximum(Rr[2, 2] - (x * Rr[0, 2] - y * Rr[1, 2]) / f, .02)

    def box(c):
        a, b, cc, d = c.photo.frame
        m = margin * c.photo.size
        t = np.linspace(0, 1, 7)
        u, v = [q.ravel() for q in np.meshgrid(a + m + (cc - a - 2 * m) * t, b + m + (d - b - 2 * m) * t)]
        p = undistort(c.intr, np.column_stack([(u - c.cx) / c.f, -(v - c.cy) / c.f]))
        p = np.column_stack([p, -np.ones(len(p))]) @ c.R @ Rr.T
        p = p[p[:, 2] < -.2]
        return np.column_stack([-p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]]) * f     # y は下向き
    a, b = box(ca), box(cb)
    if len(a) < 4 or len(b) < 4 or h <= 0:
        return None
    dm = f * base / h
    dhi, dlo = f * base / max(ca.C[2] - zhi, .15 * h), f * base / (ca.C[2] - zlo)
    span = max(dhi - dm, dm - dlo)
    g = Rr[0, 2] * base / h
    # B の位置 xb に写る水平面上の点は、A では xa - shift(xa) = xb となる xa にある
    xa = (b[:, 0] + f * base / h * (Rr[2, 2] + b[:, 1] * Rr[1, 2] / f)) / max(1 + g, .2)
    x0, x1 = max(a[:, 0].min(), xa.min() - span), min(a[:, 0].max(), xa.max() + span)
    y0, y1 = max(a[:, 1].min(), b[:, 1].min()), min(a[:, 1].max(), b[:, 1].max())
    W, H = int(x1 - x0), int(y1 - y0)
    if W < 100 or H < 100 or W * H > 6e7:
        return None

    def render(c, move):
        M = c.R @ Rr.T
        img, mask = np.zeros((H, W), np.float32), np.zeros((H, W), bool)
        src = c.w.img.astype(np.float32) / 255
        x = x0 + np.arange(W) + .5
        for s in range(0, H, 256):
            y = (y0 + np.arange(s, min(s + 256, H)) + .5)[:, None]
            X, Y = (x - shift(x, y) if move else x) / f, -y / f
            p = [M[i, 0] * X + M[i, 1] * Y - M[i, 2] for i in range(3)]
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = c.cam_to_full(-p[0] / p[2], -p[1] / p[2])
            mask[s:s + 256] = c.inside(u, v, margin) & (p[2] < 0)
            img[s:s + 256] = ndi.map_coordinates(src, [(v - c.w.y0) * c.w.sy - .5, (u - c.w.x0) * c.w.sx - .5],
                                                 order=1, mode="nearest")
        return img, mask
    A, Am = render(ca, False)
    Bi, Bm = render(cb, True)
    return dict(A=A, Am=Am, B=Bi, Bm=Bm, x0=x0, y0=y0, shift=shift, f=f, base=base, R=Rr, C=ca.C, span=span)


def pair_points(ca, cb, zlo, zhi, margin, progress=silent):
    """2枚から地上の点群を作る。戻り値: XYZ, 相関"""
    r = rectify(ca, cb, zlo, zhi, margin)
    if r is None:
        return None
    d, c, ok = disparity(r["A"], r["Am"], r["B"], r["Bm"], r["span"], progress)
    y, x = np.nonzero(ok)
    v = d[y, x]
    z = r["f"] * r["base"] / np.maximum(v + r["shift"](r["x0"] + x + .5 - v, r["y0"] + y + .5), 1e-3)
    p = np.column_stack([(r["x0"] + x + .5) / r["f"] * z, -(r["y0"] + y + .5) / r["f"] * z, -z])
    return (p @ r["R"] + r["C"]), c[y, x]
