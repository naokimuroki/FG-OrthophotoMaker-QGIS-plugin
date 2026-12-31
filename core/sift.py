# -*- coding: utf-8 -*-
"""SIFT特徴点(Lowe 2004)の抽出と対応付け。numpy と scipy だけで計算する。"""
import numpy as np
from scipy import ndimage as ndi

S = 3                      # 1オクターブの分割数
SIGMA = 1.6


def equalize(img, grid=8, clip=3.0):
    """局所的な明るさのむらを除く(CLAHE)。古い写真の周辺減光やコントラスト不足に効く。"""
    h, w = img.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    lut = np.empty((grid, grid, 256), np.float32)
    for i in range(grid):
        for j in range(grid):
            t = img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            c = np.bincount(t.ravel(), minlength=256).astype(np.float32)
            lim = clip * t.size / 256
            over = np.maximum(c - lim, 0).sum()
            c = np.minimum(c, lim) + over / 256
            lut[i, j] = np.cumsum(c) / t.size * 255
    gy = np.clip((np.arange(h) + .5) / h * grid - .5, 0, grid - 1)
    gx = np.clip((np.arange(w) + .5) / w * grid - .5, 0, grid - 1)
    i0, j0 = np.minimum(gy.astype(int), grid - 2), np.minimum(gx.astype(int), grid - 2)
    fy, fx = (gy - i0).astype(np.float32), (gx - j0).astype(np.float32)
    out = np.empty((h, w), np.float32)
    for y in range(h):                          # 行ごとに処理してメモリを抑える
        v = img[y]
        a = lut[i0[y], j0, v] * (1 - fx) + lut[i0[y], j0 + 1, v] * fx
        b = lut[i0[y] + 1, j0, v] * (1 - fx) + lut[i0[y] + 1, j0 + 1, v] * fx
        out[y] = a * (1 - fy[y]) + b * fy[y]
    return out


def _weights():
    """16×16の標本を4×4の区画へ振り分ける重み(双一次)とガウス重み。"""
    c = (np.arange(16) + .5) / 4 - .5
    w1 = np.maximum(0, 1 - np.abs(c[:, None] - np.arange(4)[None]))
    w = np.einsum("ai,bj->abij", w1, w1).reshape(256, 16)
    g = (np.arange(16) - 7.5) * .75 / 3 / 2
    g = np.exp(-(g[:, None] ** 2 + g[None] ** 2) / 2).reshape(256, 1)
    return (w * g).astype(np.float32)


_W = _weights()


def _orient(gx, gy, x, y, sig):
    """主方向。強い副方向があれば2つ目も返す。"""
    r = 8
    o = np.arange(-r, r + 1) / r * 3
    oy, ox = [t.ravel() for t in np.meshgrid(o, o, indexing="ij")]
    keep = ox ** 2 + oy ** 2 <= 9
    ox, oy = ox[keep], oy[keep]
    s = (sig * 1.5)[:, None]
    px = np.clip(np.rint(x[:, None] + ox * s), 0, gx.shape[1] - 1).astype(np.int32)
    py = np.clip(np.rint(y[:, None] + oy * s), 0, gx.shape[0] - 1).astype(np.int32)
    u, v = gx[py, px], gy[py, px]
    m = np.hypot(u, v) * np.exp(-(ox ** 2 + oy ** 2) / 2)
    b = (np.arctan2(v, u) / (2 * np.pi) * 36) % 36
    i = b.astype(np.int32) % 36
    n = len(x)
    h = np.bincount((np.arange(n)[:, None] * 36 + i).ravel(), m.ravel(), n * 36).reshape(n, 36)
    for _ in range(4):
        h = (np.roll(h, 1, 1) + h + np.roll(h, -1, 1)) / 3
    l, r_ = np.roll(h, 1, 1), np.roll(h, -1, 1)
    pk = np.where((h > l) & (h >= r_), h, 0)
    a = pk.argmax(1)
    top = pk[np.arange(n), a]
    p2 = pk.copy()
    p2[np.arange(n), a] = 0
    b2 = p2.argmax(1)
    second = p2[np.arange(n), b2] > .8 * top
    idx = np.concatenate([np.arange(n), np.nonzero(second)[0]])
    bi = np.concatenate([a, b2[second]])
    c0, cl, cr = h[idx, bi], l[idx, bi], r_[idx, bi]
    d = .5 * (cl - cr) / np.minimum(cl - 2 * c0 + cr, -1e-9)
    return idx, (bi + .5 + d) / 36 * 2 * np.pi


def _describe(gx, gy, x, y, sig, ang):
    o = (np.arange(16) - 7.5) * .75
    oy, ox = [t.ravel() for t in np.meshgrid(o, o, indexing="ij")]
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    sg = sig[:, None]
    px = np.clip(np.rint(x[:, None] + sg * (ox * c - oy * s)), 0, gx.shape[1] - 1).astype(np.int32)
    py = np.clip(np.rint(y[:, None] + sg * (ox * s + oy * c)), 0, gx.shape[0] - 1).astype(np.int32)
    u, v = gx[py, px], gy[py, px]
    m = np.hypot(u, v)
    t = ((np.arctan2(v, u) - ang[:, None]) / (2 * np.pi) * 8) % 8
    i = t.astype(np.int32)
    f = (t - i).astype(np.float32)
    n = len(x)
    out = np.zeros((n, 16, 8), np.float32)
    for k in range(8):
        w = m * ((i % 8 == k) * (1 - f) + ((i + 1) % 8 == k) * f)
        out[:, :, k] = w @ _W
    d = out.reshape(n, 128)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    d = np.minimum(d, .2)
    d /= np.abs(d).sum(1, keepdims=True) + 1e-9
    return np.sqrt(d)                          # RootSIFT


def extract(img, limit=10000, margin=.02):
    """uint8画像から特徴点。戻り値: 位置(px, 画素中心は+0.5), 128次元の記述子"""
    base = ndi.gaussian_filter(equalize(img) / 255, np.sqrt(SIGMA ** 2 - .5 ** 2), output=np.float32)
    H, W = base.shape
    k = 2 ** (1 / S)
    sig = [SIGMA * k ** i for i in range(S + 3)]
    pts, des, res = [], [], []
    scale = 1
    while min(base.shape) >= 32 and scale <= 32:
        g = [base]
        for i in range(1, S + 3):
            g.append(ndi.gaussian_filter(g[-1], np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2), truncate=3.5))
        D = np.stack([g[i + 1] - g[i] for i in range(S + 2)])
        mx = np.stack([ndi.maximum_filter(d, 3) for d in D])
        mn = np.stack([ndi.minimum_filter(d, 3) for d in D])
        for i in range(1, S + 1):
            d = D[i]
            up = (d > .008) & (d >= mx[i - 1:i + 2].max(0))
            dn = (d < -.008) & (d <= mn[i - 1:i + 2].min(0))
            c = up | dn
            c[:6], c[-6:], c[:, :6], c[:, -6:] = 0, 0, 0, 0
            y, x = np.nonzero(c)
            if not len(x):
                continue
            v = d[y, x]
            dx, dy = (d[y, x + 1] - d[y, x - 1]) / 2, (d[y + 1, x] - d[y - 1, x]) / 2
            ds = (D[i + 1][y, x] - D[i - 1][y, x]) / 2
            xx, yy = d[y, x + 1] + d[y, x - 1] - 2 * v, d[y + 1, x] + d[y - 1, x] - 2 * v
            ss = D[i + 1][y, x] + D[i - 1][y, x] - 2 * v
            xy = (d[y + 1, x + 1] - d[y + 1, x - 1] - d[y - 1, x + 1] + d[y - 1, x - 1]) / 4
            xs = (D[i + 1][y, x + 1] - D[i + 1][y, x - 1] - D[i - 1][y, x + 1] + D[i - 1][y, x - 1]) / 4
            ys = (D[i + 1][y + 1, x] - D[i + 1][y - 1, x] - D[i - 1][y + 1, x] + D[i - 1][y - 1, x]) / 4
            A = np.array([[xx, xy, xs], [xy, yy, ys], [xs, ys, ss]]).transpose(2, 0, 1).astype(float)
            b = np.stack([dx, dy, ds], 1).astype(float)
            A += np.eye(3) * 1e-9
            det3 = np.abs(np.linalg.det(A)) > 1e-14
            o = np.full((len(x), 3), 9.0)
            o[det3] = -np.linalg.solve(A[det3], b[det3][..., None])[..., 0]
            pv = np.abs(v + .5 * (b * o).sum(1))
            tr, de = xx + yy, xx * yy - xy ** 2
            ok = (np.abs(o) < 1).all(1) & (pv > .012) & (de > 0) & (tr ** 2 * 10 < 121 * de)
            x, y, o, pv = x[ok], y[ok], o[ok], pv[ok]
            if not len(x):
                continue
            px, py = x + o[:, 0], y + o[:, 1]
            sg = SIGMA * k ** (i + np.clip(o[:, 2], -.5, .5))
            G = g[i]
            gx = np.zeros_like(G)
            gy = np.zeros_like(G)
            gx[:, 1:-1] = G[:, 2:] - G[:, :-2]
            gy[1:-1] = G[2:] - G[:-2]
            # 強さの順に、場所が偏らないように絞ってから記述子を計算する
            cell = (py / base.shape[0] * 10).astype(int) * 10 + (px / base.shape[1] * 10).astype(int)
            order = np.lexsort((-pv, cell))
            rank = np.empty(len(px), int)
            cs = cell[order]
            rank[order] = np.arange(len(px)) - np.searchsorted(cs, cs)
            q = rank < max(limit // 100, 8)
            px, py, sg, pv = px[q], py[q], sg[q], pv[q]
            idx, ang = _orient(gx, gy, px, py, sg)
            for a in range(0, len(idx), 4000):
                j = idx[a:a + 4000]
                des.append(_describe(gx, gy, px[j], py[j], sg[j], ang[a:a + 4000]))
            # 2画素おきの間引きなので、番号 i は元の番号 i×scale にあたる
            pts.append(np.stack([px[idx] * scale + .5, py[idx] * scale + .5], 1))
            res.append(pv[idx])
        base = g[S][::2, ::2]
        scale *= 2
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    P, De, R = np.concatenate(pts), np.concatenate(des), np.concatenate(res)
    m = margin * max(H, W)
    ok = (P[:, 0] > m) & (P[:, 0] < W - m) & (P[:, 1] > m) & (P[:, 1] < H - m)
    P, De, R = P[ok], De[ok], R[ok]
    if len(P) > limit:
        cell = (P[:, 1] / H * 10).astype(int) * 10 + (P[:, 0] / W * 10).astype(int)
        order = np.lexsort((-R, cell))
        cs = cell[order]
        rank = np.empty(len(P), int)
        rank[order] = np.arange(len(P)) - np.searchsorted(cs, cs)
        q = np.argsort(rank, kind="stable")[:limit]
        P, De = P[q], De[q]
    return P, De


def match(a, b, ratio=.85):
    """相互に最も近く、2番目より十分近い組だけを残す。"""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), int)
    n = len(a)
    best, sec = np.empty(n, int), np.empty(n, bool)
    cmax, carg = np.full(len(b), -1.0, np.float32), np.zeros(len(b), int)
    for s in range(0, n, 2000):
        c = a[s:s + 2000] @ b.T
        i = c.argmax(1)
        r = np.arange(len(c))
        v = c[r, i]
        m = c.max(0)
        up = m > cmax
        carg[up], cmax[up] = c.argmax(0)[up] + s, m[up]
        c[r, i] = -1
        w = c.max(1)
        best[s:s + 2000] = i
        sec[s:s + 2000] = (2 - 2 * v) < ratio ** 2 * (2 - 2 * w)
    k = np.nonzero(sec & (carg[best] == np.arange(n)))[0]
    return np.column_stack([k, best[k]])
