# -*- coding: utf-8 -*-
"""写真の位置と向きを求める(相互標定・バンドル調整・基準点による絶対標定)。

カメラの式:  Xc = R (X - C),  x = -Xc[0]/Xc[2],  y = -Xc[1]/Xc[2]
真下を向いた写真では R は z 軸まわりの回転だけになる(地上は Xc[2] < 0)。
内部の補正(8個): df, cx, cy, k1, k2, k3, p1, p2
    観測値 = (1 + df) * 歪み(x, y) + (cx, cy)
    歪み = (x, y) * (1 + k1 r^2 + k2 r^4 + k3 r^6) + 接線方向(p1, p2)
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .common import SfmError, silent

R_EARTH = 6371000.0


# ---------------------------------------------------------------- 回転
def rodrigues(w):
    w = np.atleast_2d(np.asarray(w, float))
    t = np.linalg.norm(w, axis=1)
    k = w / np.maximum(t, 1e-300)[:, None]
    z = np.zeros(len(w))
    K = np.array([[z, -k[:, 2], k[:, 1]], [k[:, 2], z, -k[:, 0]], [-k[:, 1], k[:, 0], z]]).transpose(2, 0, 1)
    s, c = np.sin(t)[:, None, None], np.cos(t)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def skew(v):
    v = np.asarray(v, float)
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def rays(xy):
    """正規化座標 → カメラ座標での視線(地上へ向かう)"""
    return np.column_stack([xy, -np.ones(len(xy))])


# ---------------------------------------------------------------- レンズの補正
NI = 8


def distort(q, u, jac=False):
    x, y = u[:, 0], u[:, 1]
    r2 = x * x + y * y
    df, cx, cy, k1, k2, k3, p1, p2 = q
    g = 1 + df
    h = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    d = np.column_stack([x * h + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                         y * h + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y])
    o = g * d + [cx, cy]
    if not jac:
        return o
    n = len(u)
    s = 2 * (k1 + r2 * (2 * k2 + 3 * k3 * r2))
    M = np.empty((n, 2, 2))
    M[:, 0, 0] = h + s * x * x + 2 * p1 * y + 6 * p2 * x
    M[:, 0, 1] = M[:, 1, 0] = s * x * y + 2 * p1 * x + 2 * p2 * y
    M[:, 1, 1] = h + s * y * y + 6 * p1 * y + 2 * p2 * x
    J = np.zeros((n, 2, NI))
    J[:, :, 0] = d
    J[:, 0, 1] = J[:, 1, 2] = 1
    for k, w in ((3, r2), (4, r2 ** 2), (5, r2 ** 3)):
        J[:, :, k] = g * u * w[:, None]
    J[:, 0, 6], J[:, 1, 6] = g * 2 * x * y, g * (r2 + 2 * y * y)
    J[:, 0, 7], J[:, 1, 7] = g * (r2 + 2 * x * x), g * 2 * x * y
    return o, g * M, J


def undistort(q, xy):
    o = (np.asarray(xy, float) - q[1:3]) / (1 + q[0])
    if not np.any(q[3:]):
        return o
    t = np.concatenate([[0, 0, 0], q[3:]])
    u = o.copy()
    for _ in range(20):
        u = u + (o - distort(t, u))
    return u


# ---------------------------------------------------------------- 2枚の対応の検査
def similarity_inliers(a, b, tol, rng, iters=1500):
    """回転・拡大・平行移動だけで大まかに合う組を選ぶ(起伏によるずれは tol で許す)。"""
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    n = len(za)
    i, j = rng.integers(0, n, iters), rng.integers(0, n, iters)
    ok = np.abs(za[i] - za[j]) > .1
    i, j = i[ok], j[ok]
    if not len(i):
        return np.zeros(n, bool)
    s = (zb[i] - zb[j]) / (za[i] - za[j])
    ok = np.abs(np.log(np.maximum(np.abs(s), 1e-9))) < np.log(1.6)
    s, i = s[ok], i[ok]
    if not len(s):
        return np.zeros(n, bool)
    t = zb[i] - s * za[i]
    best, inl = -1, np.zeros(n, bool)
    for k in range(0, len(s), 256):
        e = np.abs(s[k:k + 256, None] * za + t[k:k + 256, None] - zb) < tol
        c = e.sum(1)
        m = c.argmax()
        if c[m] > best:
            best, inl = c[m], e[m]
    for _ in range(3):
        if inl.sum() < 4:
            break
        A = np.column_stack([za[inl], np.ones(inl.sum())])
        q = np.linalg.lstsq(A, zb[inl], rcond=None)[0]
        inl = np.abs(q[0] * za + q[1] - zb) < tol
    return inl


def _sampson(E, a, b):
    l1, l2 = a @ E.T, b @ E
    e = (b * l1).sum(1)
    return e / np.sqrt(l1[:, 0] ** 2 + l1[:, 1] ** 2 + l2[:, 0] ** 2 + l2[:, 1] ** 2 + 1e-18)


def relative(a, b, px, tol=1.5):
    """相互標定。a, b は正規化座標、px は1画素の大きさ。戻り値: 正しい対応か(bool)

    平地に近いと8点法は不安定なので、鉛直写真の初期値から最小二乗で求める。
    """
    za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
    q = np.linalg.lstsq(np.column_stack([za, np.ones(len(za))]), zb, rcond=None)[0]
    kap = np.angle(q[0])
    ra, rb = rays(a), rays(b)
    R = rodrigues([0, 0, kap])[0]
    t = np.array([-q[1].real, -q[1].imag, 0.0])        # b のカメラから見た a の方向(符号は不問)
    n = np.linalg.norm(t)
    if n < .03:
        return np.zeros(len(a), bool), 0.0
    t /= n
    lam = 1e-3
    for sc in (12, 6, 3) if tol > 3 else (12, 6, 3, 1.5, 1.0):
        c = sc * px
        for _ in range(8):
            B = np.linalg.svd(t[None])[2][1:]

            def f(p):
                R2 = rodrigues(p[:3])[0] @ R
                t2 = t + p[3:] @ B
                t2 /= np.linalg.norm(t2)
                return _sampson(skew(t2) @ R2, ra, rb), R2, t2
            r0 = f(np.zeros(5))[0]
            w = 1 / (1 + (r0 / c) ** 2)
            J = np.column_stack([(f(np.eye(5)[k] * 1e-6)[0] - r0) / 1e-6 for k in range(5)])
            # 傾きと基線方向は平地では分けにくいので、鉛直に近いという弱い条件を足す
            A = (J * w[:, None]).T @ J
            g = (J * w[:, None]).T @ r0
            d = -np.linalg.solve(A + lam * np.diag(np.diag(A)) + np.eye(5) * 1e-9, g)
            r1, R1, t1 = f(d)
            if np.log1p((r1 / c) ** 2).sum() <= np.log1p((r0 / c) ** 2).sum():
                R, t, lam = R1, t1, max(lam / 5, 1e-9)
                if np.abs(d).max() < 1e-7:
                    break
            else:
                lam = min(lam * 10, 1e3)
    r = _sampson(skew(t) @ R, ra, rb)
    return np.abs(r) < tol * px, float(np.linalg.norm(q[1]) if np.ndim(q[1]) else abs(q[1]))


# ---------------------------------------------------------------- 初期配置とタイポイント
def build_tracks(n_feat, pairs):
    """pairs: {(i,j): (m,2)の番号}。同じ地点を写した特徴点を1つにまとめる。"""
    off = np.concatenate([[0], np.cumsum(n_feat)])
    e = np.concatenate([np.column_stack([m[:, 0] + off[i], m[:, 1] + off[j]]) for (i, j), m in pairs.items()])
    n = off[-1]
    lab = connected_components(sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]
    used = np.unique(e)
    cam = np.searchsorted(off, used, side="right") - 1
    tr = lab[used]
    # 1枚の中に2点以上ある組は誤対応なので捨てる
    key = np.unique(tr.astype(np.int64) * len(n_feat) + cam, return_counts=True)
    bad = np.unique(key[0][key[1] > 1] // len(n_feat))
    ok = ~np.isin(tr, bad)
    used, cam, tr = used[ok], cam[ok], tr[ok]
    _, tr = np.unique(tr, return_inverse=True)
    return cam, used - off[cam], tr


def largest(n, weight):
    """最も多くの写真がつながったまとまり。weight: {(i,j): 対応の数}"""
    k = np.array(list(weight))
    lab = connected_components(sparse.coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), (n, n)), False)[1]
    return np.nonzero(lab == np.bincount(lab).argmax())[0]


def initial(n, pairs, xy, rng):
    """すべての写真を真下向き・地上を平面とみなし、位置・回転・高さを一括で求める。

    地上 g = a_i * x_i + b_i (複素数)とすると、対応点の条件が1次式になり、初期値がいらない。
    """
    W = np.zeros((n, n))
    for (i, j), m in pairs.items():
        W[i, j] = len(m)
    lab = connected_components(sparse.csr_matrix(W), False)[1]
    main = np.bincount(lab).argmax()
    use = np.nonzero(lab == main)[0]
    if len(use) < 2:
        raise SfmError("写真同士をつなげることができませんでした。"
                       "写真の重なりが不足しているか、画像枠または焦点距離が正しくない可能性があります。それぞれの設定を確認してください。")
    pos = -np.ones(n, int)
    pos[use] = np.arange(len(use))
    I, J, V, row = [], [], [], 0
    k = len(use)
    for (i, j), m in pairs.items():
        if pos[i] < 0:
            continue
        m = m[rng.permutation(len(m))[:200]]
        za, zb = xy[i][m[:, 0]] @ [1, 1j], xy[j][m[:, 1]] @ [1, 1j]
        r = np.arange(len(m)) + row
        o = np.ones(len(m))
        I += [r] * 4
        J += [o * pos[i], o * (k + pos[i]), o * pos[j], o * (k + pos[j])]
        V += [za, o, -zb, -o]
        row += len(m)
    A = sparse.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J).astype(int))), (row, 2 * k))
    root = int(np.argmax((W + W.T).sum(1)[use]))
    fix = [root, k + root]
    free = np.setdiff1d(np.arange(2 * k), fix)
    rhs = -np.asarray(A[:, [root]].todense()).ravel()
    w = np.ones(row)
    for _ in range(5):
        Aw = A[:, free].multiply(w[:, None]).tocsr()
        s = np.linalg.solve((Aw.conj().T @ Aw).toarray(), Aw.conj().T @ (rhs * w))
        e = np.abs(A[:, free] @ s - rhs)
        w = 1 / np.sqrt(1 + (e / .03) ** 2)
    z = np.zeros(2 * k, complex)
    z[root], z[free] = 1, s
    a, b = z[:k], z[k:]
    C = np.column_stack([b.real, b.imag, np.abs(a)])
    R = rodrigues(np.column_stack([np.zeros(k), np.zeros(k), -np.angle(a)]))
    return use, R, C


# ---------------------------------------------------------------- バンドル調整
class Block:
    """写真の姿勢・地上の点・内部補正をまとめて持つ。"""

    def __init__(self, R, C, X, cam, pt, xy, px):
        self.R, self.C, self.X = R, C, X
        self.cam, self.pt, self.xy = cam, pt, xy
        self.px = px                      # 1画素の大きさ(正規化座標)
        self.intr = np.zeros(NI)
        self.intr0 = np.zeros(NI)         # 内部の補正の初期値(メーカーの検定値など)
        self.cpos = self.csig = None      # 撮影位置の観測値(GPS)と誤差
        self.wobs = np.ones(len(cam))     # 観測の重み(基準点は大きくする)
        self.gcp = np.zeros(0, int)       # 基準点の点番号
        self.gcp_xyz = np.zeros((0, 3))
        self.gcp_sig = np.zeros((0, 3))

    def project(self, cam, X, jac=False):
        Rc = self.R[cam]
        P = np.einsum("nij,nj->ni", Rc, X - self.C[cam])
        iz = -1 / P[:, 2]
        u = P[:, :2] * iz[:, None]
        if not jac:
            return distort(self.intr, u)
        o, M, Ji = distort(self.intr, u, True)
        D = np.zeros((len(X), 2, 3))      # du/dP
        D[:, 0, 0] = D[:, 1, 1] = iz
        D[:, :, 2] = u * iz[:, None]
        D = M @ D
        Jr = -D @ skew(P)                 # R <- exp(w) R
        Jx = D @ Rc
        return o, np.concatenate([Jr, -Jx], 2), Jx, Ji

    def residual(self):
        return (self.project(self.cam, self.X[self.pt]) - self.xy) / self.px

    def _cost(self, scale, prior):
        e = (self.residual() ** 2).sum(1)
        c = (self.wobs * scale ** 2 * np.log1p(e / scale ** 2)).sum()
        if len(self.gcp):
            c += (((self.X[self.gcp] - self.gcp_xyz) / self.gcp_sig) ** 2).sum()
        if self.cpos is not None:
            e = ((self.C - self.cpos) / self.csig) ** 2       # GPSの外れ値に引っ張られないようにする
            c += (9 * np.log1p(e / 9)).sum()
        return c + (((self.intr - self.intr0) / prior) ** 2).sum()

    def adjust(self, scale, iters=30, prior=1e-9, progress=silent):
        """Levenberg–Marquardt。点を消去して写真の未知量だけを解く(Schur補行列)。"""
        prior = np.broadcast_to(np.asarray(prior, float), NI)
        n, m, k = len(self.R), len(self.X), 6 * len(self.R) + NI
        lam, cost = 1e-4, self._cost(scale, prior)
        no = len(self.cam)
        for it in range(iters):
            progress(100 * it / iters)
            o, Jc, Jx, Ji = self.project(self.cam, self.X[self.pt], True)
            r = (o - self.xy) / self.px
            w = np.sqrt(self.wobs / (1 + (r ** 2).sum(1) / scale ** 2))[:, None]
            r = r * w
            Jc, Jx, Ji = [J * (w / self.px)[:, :, None] for J in (Jc, Jx, Ji)]
            rows = np.arange(2 * no)
            A = sparse.csr_matrix((np.concatenate([Jc, Ji], 2).ravel(),
                                   (np.repeat(rows, 6 + NI),
                                    np.repeat(np.concatenate([self.cam[:, None] * 6 + np.arange(6),
                                                              np.tile(np.arange(k - NI, k), (no, 1))], 1), 2, 0).ravel())),
                                  (2 * no, k))
            B = sparse.csr_matrix((Jx.ravel(), (np.repeat(rows, 3),
                                   np.repeat(self.pt[:, None] * 3 + np.arange(3), 2, 0).ravel())), (2 * no, 3 * m))
            rr = r.ravel()
            U = (A.T @ A).toarray()
            ga = A.T @ rr
            i = np.arange(k - NI, k)
            U[i, i] += 1 / prior ** 2
            ga[i] += (self.intr - self.intr0) / prior ** 2
            if self.cpos is not None:
                d = self.C - self.cpos
                wc = 1 / self.csig ** 2 / (1 + (d / self.csig) ** 2 / 9)
                i = (np.arange(n)[:, None] * 6 + [3, 4, 5]).ravel()
                U[i, i] += wc.ravel()
                ga[i] += (wc * d).ravel()
            gb = (B.T @ rr).reshape(m, 3)
            V = np.zeros((m, 9))
            VV = np.einsum("nia,nib->nab", Jx, Jx).reshape(-1, 9)
            for q in range(9):
                V[:, q] = np.bincount(self.pt, VV[:, q], m)
            V = V.reshape(m, 3, 3)
            if len(self.gcp):
                d = (self.X[self.gcp] - self.gcp_xyz) / self.gcp_sig ** 2
                gb[self.gcp] += d
                V[self.gcp, [[0], [1], [2]], [[0], [1], [2]]] += (1 / self.gcp_sig ** 2).T
            W = (A.T @ B).tocsr()
            done = False
            for _ in range(8):
                Vd = V.copy()
                di = np.einsum("nii->ni", Vd)
                di += lam * di + 1e-12
                Vi = np.linalg.inv(Vd)
                Vs = sparse.bsr_matrix((Vi, np.arange(m), np.arange(m + 1)), (3 * m, 3 * m)).tocsr()
                WV = W @ Vs
                Q = U + np.diag(lam * np.diag(U) + 1e-9) - (WV @ W.T).toarray()
                da = -np.linalg.solve(Q, ga - WV @ gb.ravel())
                db = -np.einsum("nij,nj->ni", Vi, gb + (W.T @ da).reshape(m, 3))
                old = self.R, self.C, self.X, self.intr
                dc = da[:-NI].reshape(n, 6)
                self.R = rodrigues(dc[:, :3]) @ self.R
                self.C = self.C + dc[:, 3:]
                self.X = self.X + db
                self.intr = self.intr + da[-NI:]
                new = self._cost(scale, prior)
                if np.isfinite(new) and new < cost:
                    lam = max(lam / 8, 1e-10)
                    done = cost - new < 1e-6 * cost
                    cost = new
                    break
                self.R, self.C, self.X, self.intr = old
                lam *= 6
            else:
                break
            if done:
                break
        return cost

    def prune(self, limit):
        """大きく外れた観測を除き、2枚以上に写る点だけを残す。基準点は除かない。"""
        P = np.einsum("nij,nj->ni", self.R[self.cam], self.X[self.pt] - self.C[self.cam])
        g = np.isin(self.pt, self.gcp)
        ok = (((self.residual() ** 2).sum(1) < limit ** 2) & (P[:, 2] < 0)) | g
        c = np.bincount(self.pt[ok], minlength=len(self.X))
        keep = c >= 2
        keep[self.gcp] = True
        ok &= keep[self.pt]
        new = np.cumsum(keep) - 1
        self.cam, self.xy, self.wobs = self.cam[ok], self.xy[ok], self.wobs[ok]
        self.pt = new[self.pt[ok]]
        self.X = self.X[keep]
        self.gcp = new[self.gcp]

    def transform(self, s, R, t):
        """X' = s R X + t"""
        self.X = s * self.X @ R.T + t
        self.C = s * self.C @ R.T + t
        self.R = self.R @ R.T

    def undistort(self, xy):
        return undistort(self.intr, xy)

    def triangulate(self, cams, xy):
        """各写真の視線に最も近い点と、視線のずれ(px換算)を返す。"""
        cams = np.asarray(cams)
        d = np.einsum("nji,nj->ni", self.R[cams], rays(self.undistort(np.asarray(xy, float))))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        A = np.eye(3) - d[:, :, None] * d[:, None, :]
        X = np.linalg.solve(A.sum(0), np.einsum("nij,nj->i", A, self.C[cams]))
        for _ in range(5):                       # 再投影誤差を最小にする
            o, _, Jx, _ = self.project(cams, np.repeat(X[None], len(cams), 0), True)
            J = Jx.reshape(-1, 3)
            X = X - np.linalg.lstsq(J, (o - xy).ravel(), rcond=None)[0]
        e = self.project(cams, np.repeat(X[None], len(cams), 0)) - xy
        return X, np.hypot(*e.T) / self.px


def similarity(a, b):
    """b ≈ s R a + t (Umeyama 1991)"""
    ma, mb = a.mean(0), b.mean(0)
    U, D, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((a - ma) ** 2).sum()
    return s, R, mb - s * R @ ma


def level(R, C):
    """基準点がないときの鉛直方向。撮影高度がそろうこと・写真がほぼ真下向きであることを使う。"""
    size = np.median(C[:, 2]) if np.median(C[:, 2]) > 0 else 1.0
    d = (C - C.mean(0)) / size
    ax = R[:, 2]                                 # カメラの +z(空の側)
    A = d.T @ d / .004 ** 2 + len(R) * np.eye(3) / .035 ** 2 - ax.T @ ax / .035 ** 2
    u = np.linalg.eigh(A)[1][:, 0]
    u *= np.sign(u @ ax.mean(0))
    v = np.cross(u, [0, 0, 1])
    s = np.linalg.norm(v)
    return np.eye(3) if s < 1e-12 else rodrigues(v / s * np.arctan2(s, u[2]))[0]


def same_height(b, sigma, prior, scale=1.0, rounds=3, keep=False):
    """「撮影高度(海面からの高さ)はほぼ一定」という条件を足して調整する。縮尺・水平位置の自由さは変えない。

    写真だけでレンズの歪みを求めると、歪みと地形全体の反りが区別できず、弓なりに曲がる。それを防ぐ。
    """
    far = np.argsort(((b.C[:, :2] - b.C[:, :2].mean(0)) ** 2).sum(1))[-1]
    near = np.argmax(((b.C[:, :2] - b.C[far, :2]) ** 2).sum(1))
    old = b.cpos, b.csig
    for _ in range(rounds):
        H = b.C[:, 2] + drop(b.C)
        b.cpos = b.C.copy()
        b.cpos[:, 2] = np.median(H) - drop(b.C)
        b.csig = np.tile([1e4 * sigma, 1e4 * sigma, sigma], (len(H), 1)).astype(float)
        if not keep:
            b.csig[[far, near], :2] = sigma / 10          # 位置・向き・縮尺が動かないように2枚を留める
        b.adjust(scale, 30, prior)
    b.cpos, b.csig = old


def drop(xy):
    """地球の丸みによる沈み(m)。原点からの距離で決まる。"""
    return (xy[..., 0] ** 2 + xy[..., 1] ** 2) / (2 * R_EARTH)
