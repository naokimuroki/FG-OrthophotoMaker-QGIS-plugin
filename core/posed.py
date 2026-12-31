# -*- coding: utf-8 -*-
"""斜めに撮影された写真を含むときの、写真のつなぎ方と撮影位置・向きの初期値。

真下の写真では「地上は平面、写真はほぼ鉛直」という条件から初期値を求めるが、斜めの写真では成り立たない。
代わりに、ドローンが記録したカメラの向き(ジンバルの角度)と位置を出発点にする。
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import geometry as geo


def rotation(yaw, pitch, roll=0.0):
    """記録された角度(度) → 回転行列(地上 → カメラ)"""
    y, p, r = np.radians([yaw, pitch, roll])
    look = np.array([np.cos(p) * np.sin(y), np.cos(p) * np.cos(y), np.sin(p)])
    right = np.array([np.cos(y), -np.sin(y), 0.0])
    up = np.cross(right, look)
    c, s = np.cos(r), np.sin(r)
    return np.stack([c * right - s * up, s * right + c * up, -look])


def start(photos):
    """写真ごとの向きと位置(東・北・高さ m)、地表のおよその高さ"""
    la, lo, al = [np.array([p.meta[k] for p in photos], float) for k in ("lat", "lon", "alt")]
    lat0 = np.radians(la.mean())
    C = np.column_stack([np.radians(lo - lo.mean()) * np.cos(lat0) * geo.R_EARTH, np.radians(la - la.mean()) * geo.R_EARTH, al])
    rel = np.array([p.meta.get("rel") or np.nan for p in photos], float)
    ground = float(np.nanmedian(al - rel)) if np.isfinite(rel).any() else float(al.min() - 30)
    C[:, 2] -= ground
    return np.stack([rotation(*p.meta["pose"]) for p in photos]), C


def _views(R, C, half, far):
    """写る範囲の格子点を、高さ0の平面に落とした位置。遠すぎる点と水平線より上は NaN"""
    gx, gy = np.meshgrid(np.linspace(-.9, .9, 9) * half[0], np.linspace(-.9, .9, 7) * half[1])
    d = np.column_stack([gx.ravel(), gy.ravel(), -np.ones(gx.size)])
    out = np.full((len(R), gx.size, 3), np.nan)
    for i in range(len(R)):
        v = d @ R[i]
        h = max(C[i, 2], 2.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(v[:, 2] < -.02, -h / v[:, 2], np.nan)
        t[t * np.linalg.norm(v, axis=1) > far] = np.nan
        out[i] = C[i] + t[:, None] * v
    return out


def candidates(R, C, half, share=.15, angle=50, most=26):
    """同じ場所を、近い向きから写している組。戻り値: [(i, j)]"""
    n = len(R)
    far = max(4 * np.median(np.maximum(C[:, 2], 5)), 60)
    G = _views(R, C, half, far)
    S = np.zeros((n, n))
    for i in range(n):
        g = G[i][np.isfinite(G[i][:, 0])]
        if len(g) < 5:
            continue
        a = g - C[i]
        a /= np.linalg.norm(a, axis=1)[:, None]
        for j in range(n):
            if i == j:
                continue
            q = (g - C[j]) @ R[j].T
            b = g - C[j]
            r = np.linalg.norm(b, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ok = (q[:, 2] < 0) & (np.abs(q[:, 0] / q[:, 2]) < half[0] * 1.1) & (np.abs(q[:, 1] / q[:, 2]) < half[1] * 1.1)
            c = (a * b).sum(1) / r
            z = np.linalg.norm(g - C[i], axis=1) / r
            ok &= (c > np.cos(np.radians(angle))) & (z > 1 / 2.5) & (z < 2.5)
            S[i, j] = (ok * np.clip(c, 0, 1) ** 2).sum() / G.shape[1]
    S = np.maximum(S, S.T)
    keep = np.zeros((n, n), bool)
    for i in range(n):
        k = np.argsort(-S[i])[:most]
        keep[i, k[S[i, k] > share]] = True
    keep |= keep.T
    return [(i, j) for i in range(n) for j in range(i + 1, n) if keep[i, j]]


def _homography(a, b, tol, rng, iters=800):
    """平面の写り方に近い対応を選ぶ(起伏によるずれは tol で許す)"""
    n = len(a)
    k = np.stack([rng.permutation(n)[:4] for _ in range(iters)])
    x, y, u, v = a[k, 0], a[k, 1], b[k, 0], b[k, 1]
    o, z = np.ones_like(x), np.zeros_like(x)
    A = np.concatenate([np.stack([x, y, o, z, z, z, -u * x, -u * y], -1), np.stack([z, z, z, x, y, o, -v * x, -v * y], -1)], 1)
    ok = np.abs(np.linalg.det(A)) > 1e-9
    if not ok.any():
        return np.zeros(n, bool)
    h = np.linalg.solve(A[ok], np.concatenate([u, v], 1)[ok][..., None])[..., 0]
    H = np.concatenate([h, np.ones((len(h), 1))], 1).reshape(-1, 3, 3)
    p = np.einsum("kij,nj->kni", H, np.column_stack([a, np.ones(n)]))
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.hypot(p[..., 0] / p[..., 2] - b[:, 0], p[..., 1] / p[..., 2] - b[:, 1])
    s = np.minimum(np.nan_to_num(e, nan=9), tol).sum(1)
    return np.nan_to_num(e[s.argmin()], nan=9) < tol


def verify(a, b, R0, t0, px, tol, rng):
    """対応 a, b(正規化座標)が、2枚の位置関係と合うか。R0, t0: 記録から求めた相対的な向きと基線(カメラ b の座標)

    戻り値: 正しい対応か、直した相対的な向き(b ← a)
    """
    none = np.zeros(len(a), bool), None
    k = _homography(a, b, .06, rng)
    if k.sum() < 20:
        return none
    ra, rb = geo.rays(a), geo.rays(b)
    # 撮影位置がほとんど同じ組は、向きの違いだけで合う
    n = np.linalg.norm(t0)
    A, B = [q[k] / np.linalg.norm(q[k], axis=1)[:, None] for q in (ra, rb)]
    U, _, Vt = np.linalg.svd(B.T @ A)
    Rk = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    e = np.linalg.norm(rb / np.linalg.norm(rb, axis=1)[:, None] - (ra / np.linalg.norm(ra, axis=1)[:, None]) @ Rk.T, axis=1)
    if (e < 3 * px).sum() > .6 * k.sum():
        return e < 6 * px, Rk
    if n < 1e-6:
        return none
    best = None
    for Rs in (R0, Rk):
        R, t = Rs.copy(), t0 / n
        lam, use = 1e-3, k.copy()
        for sc in (40, 15, 6, 3, max(tol / 1.5, 1.0)):
            c = sc * px
            for _ in range(12):
                Bs = np.linalg.svd(t[None])[2][1:]

                def f(p):
                    R2 = geo.rodrigues(p[:3])[0] @ R
                    t2 = t + p[3:] @ Bs
                    t2 /= np.linalg.norm(t2)
                    return geo._sampson(geo.skew(t2) @ R2, ra[use], rb[use]), R2, t2
                r0 = f(np.zeros(5))[0]
                w = 1 / (1 + (r0 / c) ** 2)
                J = np.column_stack([(f(np.eye(5)[q] * 1e-6)[0] - r0) / 1e-6 for q in range(5)])
                M, g = (J * w[:, None]).T @ J, (J * w[:, None]).T @ r0
                d = -np.linalg.solve(M + lam * np.diag(np.diag(M)) + np.eye(5) * 1e-9, g)
                r1, R1, t1 = f(d)
                if np.log1p((r1 / c) ** 2).sum() <= np.log1p((r0 / c) ** 2).sum():
                    R, t, lam = R1, t1, max(lam / 5, 1e-9)
                    if np.abs(d).max() < 1e-7:
                        break
                else:
                    lam = min(lam * 10, 1e3)
        ok = np.abs(geo._sampson(geo.skew(t) @ R, ra, rb)) < tol * px
        ok &= np.hypot(*(b - _transfer(a, k & ok, b)).T) < .12 if (k & ok).sum() >= 8 else False
        if best is None or ok.sum() > best[0].sum():
            best = ok, R
    return best


def _transfer(a, k, b):
    """対応全体をなめらかな変換で表したときの位置。離れた誤対応(似た模様)を除くために使う"""
    q = np.column_stack([np.ones(len(a)), a, a ** 2, a[:, :1] * a[:, 1:]])
    return q @ np.linalg.lstsq(q[k], b[k], rcond=None)[0]


def average(R, rel, sigma=np.radians(3.0)):
    """組ごとの相対的な向きと、記録された向きが最も矛盾しない、写真ごとの向きを求める。rel: {(i,j): (R_ji, 重み)}"""
    R = R.copy()
    n = len(R)
    R0 = R.copy()
    ij = list(rel)
    for it in range(20):
        I, J, V, r = [], [], [], []
        for q, (i, j) in enumerate(ij):
            E = rel[i, j][0] @ R[i] @ R[j].T                     # 合っていれば単位行列
            e = _log(E)
            w = np.sqrt(rel[i, j][1]) / np.radians(.3) / np.hypot(1, np.linalg.norm(e) / np.radians(2 if it > 5 else 8))
            # R_i <- exp(a_i) R_i:  e + S a_i - a_j = 0
            S = rel[i, j][0]
            for a in range(3):
                I += [3 * q + a] * 4
                J += [3 * i, 3 * i + 1, 3 * i + 2, 3 * j + a]
                V += [w * S[a, 0], w * S[a, 1], w * S[a, 2], -w]
            r.append(-w * e)
        m = 3 * len(ij)
        for i in range(n):
            e = _log(R0[i] @ R[i].T)
            for a in range(3):
                I.append(m + 3 * i + a)
                J.append(3 * i + a)
                V.append(1 / sigma)
            r.append(e / sigma)
        A = sparse.csr_matrix((V, (I, J)), (m + 3 * n, 3 * n))
        d = spsolve((A.T @ A).tocsc(), A.T @ np.concatenate(r)).reshape(n, 3)
        R = geo.rodrigues(d) @ R
        if np.abs(d).max() < 1e-6:
            break
    return R


def _log(E):
    c = np.clip((np.trace(E) - 1) / 2, -1, 1)
    t = np.arccos(c)
    v = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
    return v * (t / np.sin(t) if t > 1e-9 else 1.0)


def positions(R, C0, sig, cam, pt, xy, px, rounds=12):
    """向きを固定して、撮影位置と地上の点を一括で求める(1次式なので初期値がいらない)。sig: 記録された位置の誤差(m)

    戻り値: 撮影位置、地上の点、使える点か
    """
    n, m = len(R), int(pt.max()) + 1
    d = np.einsum("nji,nj->ni", R[cam], geo.rays(xy))
    d /= np.linalg.norm(d, axis=1)[:, None]
    P = np.eye(3) - d[:, :, None] * d[:, None, :]             # 視線に直角な成分を取り出す
    C, w, dist = C0.copy(), np.ones(len(cam)), np.full(len(cam), max(float(np.median(C0[:, 2])), 5.0))
    ij = (cam[:, None, None] * 3 + np.arange(3)[None, None, :]) * np.ones((1, 3, 1), int)
    row = (pt[:, None, None] * 3 + np.arange(3)[None, :, None]) * np.ones((1, 1, 3), int)
    for it in range(rounds):
        s = (30 if it < 3 else 10 if it < 7 else 4) * px
        k = (w / (dist * s) ** 2)[:, None, None] * P
        V = np.zeros((m, 9))
        kk = k.reshape(-1, 9)
        for q in range(9):
            V[:, q] = np.bincount(pt, kk[:, q], m)
        V = V.reshape(m, 3, 3)
        V[:, [0, 1, 2], [0, 1, 2]] += 1e-6 * np.trace(V, axis1=1, axis2=2)[:, None] + 1e-9
        Vi = np.linalg.inv(V)
        B = sparse.csr_matrix((k.ravel(), (row.ravel(), ij.ravel())), (3 * m, 3 * n))
        Vs = sparse.bsr_matrix((Vi, np.arange(m), np.arange(m + 1)), (3 * m, 3 * m)).tocsr()
        U = np.zeros((n, 9))
        for q in range(9):
            U[:, q] = np.bincount(cam, kk[:, q], n)
        S = -(B.T @ Vs @ B).toarray()
        for i in range(n):
            S[3 * i:3 * i + 3, 3 * i:3 * i + 3] += U[i].reshape(3, 3)
        e = (C - C0) / sig
        g = 1 / sig ** 2 / (1 + (it > 6) * (e / 3) ** 2)     # 記録の外れ値に引っ張られないようにする
        S[np.arange(3 * n), np.arange(3 * n)] += g.ravel()
        C = np.linalg.solve(S, (g * C0).ravel()).reshape(n, 3)
        X = (Vs @ (B @ C.ravel())).reshape(m, 3)
        # 視線のずれだけを小さくすると全体が縮むので、記録された位置の広がりに縮尺をそろえる
        a, b = C - np.median(C, 0), C0 - np.median(C0, 0)
        f = np.sum(b * b) / max(np.sum(a * b), 1e-9) if it < rounds - 1 else np.sum(a * b) / max(np.sum(a * a), 1e-9)
        t = np.median(C0 - f * C, 0)
        C, X = f * C + t, f * X + t
        v = X[pt] - C[cam]
        z = (v * d).sum(1)
        dist = np.maximum(z, 1.0)
        r = np.linalg.norm(np.einsum("nij,nj->ni", P, v), axis=1) / dist
        w = np.where(z > 0, 1 / (1 + (r / s) ** 2) ** 2, 1e-4)
    return C, X, (r < 12 * px) & (z > 0)


def connected(b, least=25):
    """3枚以上の写真、または十分な角度で見えている共通点だけを使って、しっかりつながっている写真を選ぶ。"""
    n, m = len(b.R), len(b.X)
    v = b.X[b.pt] - b.C[b.cam]
    v /= np.linalg.norm(v, axis=1)[:, None]
    s = np.stack([np.bincount(b.pt, v[:, k], m) for k in range(3)], 1) / np.bincount(b.pt, minlength=m)[:, None]
    ok = np.linalg.norm(s, axis=1) < np.cos(np.radians(1.5))          # 視線同士の角度がおよそ3°以上
    k = ok[b.pt]
    A = sparse.csr_matrix((np.ones(k.sum()), (b.cam[k], b.pt[k])), (n, m))
    W = (A @ A.T).tocoo()
    e = (W.row < W.col) & (W.data >= least)
    if not e.any():
        return np.zeros(0, int)
    return geo.largest(n, {(int(i), int(j)): 1 for i, j in zip(W.row[e], W.col[e])})


def usable(R, half, low=12):
    """DSMとオルソ画像に使える写真か。画面の上端が水平線より十分低い(遠くまで写り込まない)ものだけを使う。"""
    e = np.array([[x, y, -1.0] for x in (-half[0], half[0]) for y in (-half[1], half[1])])
    e /= np.linalg.norm(e, axis=1)[:, None]
    return np.array([(e @ r)[:, 2].max() < -np.sin(np.radians(low)) for r in R])


def pairs(R, C, z, half, ok):
    """高さを計算する組。写る範囲の重なりと、視線の角度が適度な相手を、4つの方向ごとに選ぶ。"""
    C = C - [0, 0, z]
    far = 4 * float(np.median(C[:, 2]))
    G = _views(R, C, half, far)
    S, got = {}, set()
    for i in np.nonzero(ok)[0]:
        g = G[i][np.isfinite(G[i][:, 0])]
        r0 = np.linalg.norm(g - C[i], axis=1)
        for j in np.nonzero(ok)[0]:
            if i == j or R[i][2] @ R[j][2] < .9:
                continue
            q = (g - C[j]) @ R[j].T
            r = np.linalg.norm(g - C[j], axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (q[:, 2] < 0) & (np.abs(q[:, 0] / q[:, 2]) < half[0]) & (np.abs(q[:, 1] / q[:, 2]) < half[1])
            s &= (r / r0 < 1.6) & (r0 / r < 1.6)
            if s.sum() < 9:
                continue
            c = ((g - C[i]) * (g - C[j])).sum(1) / r / r0
            a = float(np.median(np.arccos(np.clip(c[s], -1, 1))))
            v = R[i] @ (C[j] - C[i])
            # 奥行きの方向に並ぶ組は、平行化すると画像が大きくゆがむ
            if not np.radians(5) < a < np.radians(35) or abs(v[2]) > .5 * np.linalg.norm(v):
                continue
            k = 0 if abs(v[0]) > abs(v[1]) else 1
            S.setdefault((i, k, v[k] > 0), []).append((s.mean() * min(a, np.radians(22)), j))
    for (i, _, _), c in S.items():
        j = max(c)[1]
        got.add((int(min(i, j)), int(max(i, j))))
    return sorted(got)
