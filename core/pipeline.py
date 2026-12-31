# -*- coding: utf-8 -*-
"""処理全体の流れ。QGIS の画面には依存しない(osgeo・numpy・scipy だけを使う)。"""
import copy
import itertools
import json
import os

import numpy as np
from osgeo import osr
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import dense, geometry as geo, oblique, photo as ph, posed, product, sift
from .common import SfmError, cpus, parallel, silent, sub

FEATURE_SIZE = 2400        # 特徴点を探すときの枠の幅(px)
NOMINAL = 6000.0           # 撮影高度が分からない段階で仮に置く対地高度(m)


class Gcp:
    """基準点。obs: {写真の番号: (元画像の x, y)}"""

    def __init__(self, name, e, n, h, role="control"):
        self.name, self.e, self.n, self.h, self.role, self.obs = name, e, n, h, role, {}


# 内部の補正をどこまで動かすか(標準偏差)。df, cx, cy, k1, k2, k3, p1, p2
FIXED = np.full(8, 1e-9)
FILM = np.array([3e-3, 1e-3, 1e-3, 5e-3, 5e-3, 1e-9, 1e-9, 1e-9])          # フィルム(基準点が十分あるとき)
RADIAL = np.array([1e-9, 1e-9, 1e-9, 1e-2, 1e-2, 1e-9, 1e-9, 1e-9])      # フィルム(写真の重なりだけで求めるとき)
KNOWN = np.array([3e-3, 2e-3, 2e-3, 1e-2, 1e-2, 1e-2, 5e-4, 5e-4])        # メーカーの検定値あり
FREE = np.array([2e-2, 1e-2, 1e-2, .2, .1, .05, 3e-3, 3e-3])               # デジタルで検定値なし


class Project:
    def __init__(self, photos, focal_mm, film_mm):
        if len(photos) < 2:
            raise SfmError("写真合わせには、2枚以上の写真が必要です。「1 写真取込」で写真を追加してください。")
        dig = [p.digital for p in photos]
        if any(dig) and not all(dig):
            raise SfmError("デジタルカメラの写真と、スキャンした写真が混在しています。カメラの条件が異なるため、一緒に処理できません。どちらか一方だけにしてください。")
        self.digital = all(dig)
        self.photos, self.ratio, self.lens = photos, focal_mm / film_mm, None
        if self.digital:
            r = [p.meta["ratio"] for p in photos]
            if max(r) / min(r) > 1.02:
                raise SfmError("焦点距離の異なる写真が混在しています。同じカメラを使用し、同じ焦点距離で撮影された写真だけにしてください。")
            self.ratio = float(np.median(r))
            q = [p.meta["lens"] for p in photos if "lens" in p.meta]
            if len(q) == len(photos):
                self.lens = np.median(q, 0)
        self.feat, self.use, self.free, self.block = [], None, None, None
        self.xy, self.match, self.off, self.links = [], {}, set(), None      # 照合した特徴点、組ごとの対応、使わない組、組と点の関係
        self.origin, self.scale, self.metric, self.stats = (0.0, 0.0), 1.0, False, {}
        self.work, self.ref = {}, None

    @property
    def posed(self):
        """斜めに撮影された写真を含み、すべての写真にカメラの向きと位置が記録されているか"""
        q = [p.meta for p in self.photos]
        return self.digital and all("pose" in m and "lon" in m and m.get("alt") is not None for m in q) \
            and any(m["pitch"] > -75 for m in q)

    @property
    def has_gps(self):
        return sum(p.meta.get("alt") is not None and "lon" in p.meta for p in self.photos) >= 3

    def _near(self):
        """GPSがあれば、写る範囲が重なりそうな組だけにする。"""
        n = len(self.photos)
        todo = list(itertools.combinations(range(n), 2))
        if not all("lon" in p.meta for p in self.photos):
            return todo, False
        la = np.radians([p.meta["lat"] for p in self.photos])
        xy = np.column_stack([np.radians([p.meta["lon"] for p in self.photos]) * np.cos(la.mean()), la]) * geo.R_EARTH
        rel = [p.meta["rel"] for p in self.photos if p.meta.get("rel")]
        d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        lim = np.sort(d, 1)[:, min(18, n - 1)]
        if rel:                                    # 写る範囲の長辺の9割まで。離陸地点より低い土地も見込む
            lim = np.minimum(lim, max(np.median(rel), 10) * 1.4 / self.ratio * .9)
        return [(i, j) for i, j in todo if d[i, j] <= max(lim[i], lim[j])], True

    # ------------------------------------------------------------ 写真合わせ
    def take(self, old, off):
        """同じ写真を照合した結果を引き継ぐ。off: 使わない写真の組"""
        self.xy, self.match, self.work, self.px, self.off = old.xy, old.match, old.work, old.px, set(off)
        self.stats, self.ref = dict(size=old.stats["size"]), (old.use, old.free.C)

    def align(self, progress=silent):
        n = len(self.photos)
        q0 = np.zeros(geo.NI) if self.lens is None else np.asarray(self.lens, float)
        if self.match:
            size = self.stats["size"]
        else:
            size = min(FEATURE_SIZE, int(max(p.size for p in self.photos)))
            self.px = 1 / (size * self.ratio)

            def feature(i):
                w = self.photos[i].working(size)
                uv, d = sift.extract(w.img, 10000 if n <= 40 else 7000)
                return w, ph.full_to_norm(self.photos[i], w.to_full(uv), self.ratio), d
            r = parallel(feature, range(n), cpus(6),
                         lambda k: progress(40 * k / n, f"特徴点を抽出しています（{k}/{n} 枚）"))
            self.work = {i: v[0] for i, v in enumerate(r)}
            self.feat = [v[1:] for v in r]
            for p, f in zip(self.photos, self.feat):
                if len(f[0]) < 50:
                    raise SfmError(f"{p.name} から、十分な数の特徴点を抽出できませんでした。写真が不鮮明ではないか、画像枠が正しいかを確認してください。")
            got = (self._match_posed if self.posed else self._match_flat)([f[0] for f in self.feat], q0, progress)
            self._pack([f[0] for f in self.feat], got)
            self.feat = []
        on = {k: v for k, v in self.match.items() if k not in self.off}
        if not on:
            raise SfmError("写真合わせに使用する写真の組がありません。「2 写真合わせ」の「写真合わせに使用する写真の組」で、使用する組の「使用」にチェックを付けてください。")
        use, b = (self._solve_posed if self.posed else self._solve_flat)(self.xy, on, q0, progress)
        if self.ref is not None:                             # 前の結果と見比べられるように、水平の向きと位置をそろえる
            _, i, j = np.intersect1d(use, self.ref[0], return_indices=True)
            if len(i) >= 2:
                za, zb = [q[:, :2] @ [1, 1j] for q in (b.C[i], self.ref[1][j])]
                b.transform(1.0, geo.rodrigues([0, 0, np.angle(((zb - zb.mean()) * (za - za.mean()).conj()).sum())])[0], np.zeros(3))
                b.transform(1.0, np.eye(3), np.array([*(self.ref[1][j] - b.C[i]).mean(0)[:2], 0]))
        pos = -np.ones(n, int)
        pos[use] = np.arange(len(use))
        self.use, self.free, self.block, self.metric = use, b, b, False
        r = np.hypot(*b.residual().T)
        c = np.bincount(b.cam, minlength=len(use))
        self.stats = dict(reproj=float(np.median(r)), reproj90=float(np.percentile(r, 90)),
                          points=len(b.X), per_photo={int(use[i]): int(c[i]) for i in range(len(use))},
                          dropped=[self.photos[i].name for i in range(n) if pos[i] < 0], size=size)
        self.stats["weak"] = [self.photos[use[i]].name for i in range(len(use)) if c[i] < 40]
        self.stats["pairs"] = [(int(i), int(j), len(m), self._pair_error((i, j))) for (i, j), (m, _) in self.match.items()]
        progress(100, "撮影位置と傾きの計算が完了しました")
        return self.stats

    def _pack(self, xy, got):
        """対応の付いた特徴点だけを残す。got: {(i, j): (対応の番号, 相対的な向き)}"""
        self.xy, new = [], []
        for i, v in enumerate(xy):
            q = [m[:, k.index(i)] for k, (m, _) in got.items() if i in k]
            u = np.unique(np.concatenate(q)) if q else np.zeros(0, int)
            t = np.full(len(v), -1)
            t[u] = np.arange(len(u))
            new.append(t)
            self.xy.append(np.asarray(v[u], float))
        self.match = {(i, j): (np.column_stack([new[i][m[:, 0]], new[j][m[:, 1]]]), E) for (i, j), (m, E) in got.items()}

    # ------------------------------------------------------------ 写真の組
    def pair_points(self, ij):
        """写真の組の共通点。戻り値: 地上の位置(写真合わせの結果の座標)、ずれ(px)、2枚の写真の上の位置(元画像 px)"""
        b, pos = self.free, {int(p): k for k, p in enumerate(self.use)}
        if ij[0] not in pos or ij[1] not in pos:
            return np.zeros((0, 3)), np.zeros(0), [np.zeros((0, 2))] * 2
        q = [pos[i] for i in ij]
        if ij in self.match:
            m = self.match[ij][0]
            xy = [self.xy[i][m[:, k]] for k, i in enumerate(ij)]
            d = [geo.rays(b.undistort(v)) @ b.R[c] for v, c in zip(xy, q)]
            d = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in d]
            w, c = b.C[q[1]] - b.C[q[0]], (d[0] * d[1]).sum(1)
            e = np.maximum(1 - c * c, 1e-12)
            t0, t1 = (d[0] @ w - c * (d[1] @ w)) / e, (c * (d[0] @ w) - d[1] @ w) / e
            X = (b.C[q[0]] + t0[:, None] * d[0] + b.C[q[1]] + t1[:, None] * d[1]) / 2
            err = np.max([np.hypot(*(b.project(np.full(len(X), c), X) - v).T) for c, v in zip(q, xy)], 0) / self.px
            err[(t0 <= 0) | (t1 <= 0) | ~np.isfinite(err)] = 1e3
        else:                                               # 照合の結果を保存していない、以前の版のファイル
            r = [np.nonzero(b.cam == c)[0] for c in q]
            t = np.intersect1d(b.pt[r[0]], b.pt[r[1]])
            k = [v[np.isin(b.pt[v], t)] for v in r]
            k = [v[np.unique(b.pt[v], return_index=True)[1]] for v in k]
            X, xy = b.X[t], [b.xy[v] for v in k]
            err = np.max([np.hypot(*(b.project(b.cam[v], X) - b.xy[v]).T) for v in k], 0) / self.px if len(t) else np.zeros(0)
        return X, err, [ph.norm_to_full(self.photos[i], v, self.ratio) for i, v in zip(ij, xy)]

    def _pair_error(self, ij):
        e = self.pair_points(ij)[1]
        return float(np.median(e)) if len(e) else None

    def alive(self, off):
        """使わない組を除いたときに、写真合わせの結果に残る点か"""
        b = self.free
        if self.links is None:
            pos = {int(p): k for k, p in enumerate(self.use)}
            pt = [np.full(len(v) + 1, -1) for v in self.xy]
            for i, k in pos.items():
                o = np.nonzero(b.cam == k)[0]
                if self.match and len(o) and len(self.xy[i]):
                    d, f = cKDTree(self.xy[i]).query(b.xy[o], distance_upper_bound=self.px * .01)
                    pt[i][np.where(np.isfinite(d), f, -1)] = b.pt[o]
                    pt[i][-1] = -1
            e = []
            if self.match:
                for ij, (m, _) in self.match.items():
                    a, c = pt[ij[0]][m[:, 0]], pt[ij[1]][m[:, 1]]
                    e.append((ij, a[(a == c) & (a >= 0)]))
            else:
                see = [np.unique(b.pt[b.cam == k]) for k in range(len(self.use))]
                e = [((i, j), np.intersect1d(see[pos[i]], see[pos[j]])) for i, j, *_ in self.stats["pairs"] if i in pos and j in pos]
            self.links = e
        n, on = np.zeros(len(b.X), int), np.zeros(len(b.X), int)
        for ij, t in self.links:
            np.add.at(n, t, 1)
            if ij not in off:
                np.add.at(on, t, 1)
        return (n == 0) | (on > 0)

    def where(self, obs):
        """2枚以上で位置の分かる地点が、ほかの写真のどこに写るはずか。{写真の番号: (x, y)}"""
        pos = {int(p): k for k, p in enumerate(self.use)}
        o = [(pos[i], ph.full_to_norm(self.photos[i], np.array([uv], float), self.ratio)[0]) for i, uv in obs.items() if i in pos]
        if len(o) < 2:
            return {}
        X = self.free.triangulate([k for k, _ in o], [v for _, v in o])[0]
        out = {}
        for i, c in zip(self.use, self._cams(self.free)):
            u, v = c.world_to_full(*[np.array([t]) for t in X])
            if c.inside(u, v, .01)[0]:
                out[int(i)] = (float(u[0]), float(v[0]))
        return out

    def _match_flat(self, xy, q0, progress):
        """真下を撮影した写真の照合"""
        flat = [geo.undistort(q0, v) for v in xy]
        # 検定値のないデジタルカメラでは、歪みを求めるまでは端の対応がずれるので、緩く判定する
        loose = self.digital and self.lens is None
        todo, _ = self._near()

        def pair(ij):
            i, j = ij
            rng = np.random.default_rng(i * 1009 + j)
            m = sift.match(self.feat[i][1], self.feat[j][1])
            if len(m) < 12:
                return None
            a, b = flat[i][m[:, 0]], flat[j][m[:, 1]]
            k = geo.similarity_inliers(a, b, .08, rng)
            if k.sum() < 20:
                return None
            ok = geo.relative(a[k], b[k], self.px, 6 if loose else 1.5)[0]
            return m[k][ok] if ok.sum() >= 25 and ok.sum() >= .4 * k.sum() else None
        r = parallel(pair, todo, cpus(6),
                     lambda k: progress(40 + 45 * k / max(len(todo), 1), f"写真を照合しています（{k}/{len(todo)} 組）"))
        pairs = {ij: (m, None) for ij, m in zip(todo, r) if m is not None}
        if not pairs:
            raise SfmError("重なりのある写真の組が見つかりませんでした。写真の重なりが不足しているか、画像枠または焦点距離が正しくない可能性があります。それぞれの設定を確認してください。")
        return pairs

    def _solve_flat(self, xy, pairs, q0, progress):
        """真下を撮影した写真。地上を平面、写真をほぼ鉛直とみなした初期値から解く。"""
        n, loose = len(xy), self.digital and self.lens is None
        flat, pairs = [geo.undistort(q0, v) for v in xy], {k: v[0] for k, v in pairs.items()}
        progress(86, "撮影位置と傾きを計算しています")
        rng = np.random.default_rng(0)
        use, R, C = geo.initial(n, pairs, flat, rng)
        pos = -np.ones(n, int)
        pos[use] = np.arange(len(use))
        pairs = {k: v for k, v in pairs.items() if pos[k[0]] >= 0}
        cam, ft, tr = geo.build_tracks([len(v) for v in xy], pairs)
        ofs = np.cumsum([0] + [len(v) for v in xy])
        obs, und = [np.concatenate(v)[ofs[cam] + ft] for v in (xy, flat)]
        cam = pos[cam]
        G = (np.einsum("nji,nj->ni", R[cam], geo.rays(und)) * C[cam, 2:] + C[cam])[:, :2]
        k, tr = self._thin(G, tr, rng, max(20000, 400 * len(use)))
        cam, ft, obs, G = cam[k], ft[k], obs[k], G[k]
        cnt = np.bincount(tr)
        X = np.column_stack([np.bincount(tr, G[:, 0]) / cnt, np.bincount(tr, G[:, 1]) / cnt, np.zeros(len(cnt))])
        b = geo.Block(R, C, X, cam, tr, obs, self.px)
        b.intr, b.intr0 = q0.copy(), q0.copy()
        prior = FIXED if not self.digital else FREE if loose else KNOWN
        for s, (sc, lim) in enumerate(((30, 60), (8, 16), (2, 5), (1, 3), (1, 2.5 if self.digital else 3))):
            b.adjust(sc, prior=FIXED if s == 0 else prior, progress=sub(progress, 86 + s * 2.6, 88.6 + s * 2.6))
            b.prune(lim)
        U = geo.level(b.R, b.C)
        b.transform(1.0, U, np.zeros(3))
        s = 1 / (np.median(b.C[:, 2]) - np.median(b.X[:, 2]))
        b.transform(s, np.eye(3), -s * np.array([*b.C.mean(0)[:2], np.median(b.X[:, 2])]))
        if not self.digital and len(use) >= 5:
            # 地球の丸みを正しく扱うため、画角と標準的な縮尺から実寸に近い大きさにしてから解く
            H = NOMINAL
            b.transform(H, np.eye(3), np.zeros(3))
            geo.same_height(b, .0012 * H, RADIAL)
            b.prune(2.5)
            geo.same_height(b, .0012 * H, RADIAL, rounds=2)
            b.transform(1 / H, np.eye(3), np.zeros(3))
        return use, b

    def _match_posed(self, xy, q0, progress):
        """斜めの写真を含むときの照合。記録されたカメラの向きと位置を手がかりにする。"""
        flat = [geo.undistort(q0, v) for v in xy]
        R0, C0 = posed.start(self.photos)
        p = self.photos[0]
        todo = posed.candidates(R0, C0, (.5 / self.ratio * p.width / p.size, .5 / self.ratio * p.height / p.size))
        tol = 6 if self.lens is None else 3

        def pair(ij):
            i, j = ij
            m = sift.match(self.feat[i][1], self.feat[j][1])
            if len(m) < 30:
                return None
            ok, E = posed.verify(flat[i][m[:, 0]], flat[j][m[:, 1]], R0[j] @ R0[i].T, R0[j] @ (C0[i] - C0[j]), self.px, tol,
                                 np.random.default_rng(i * 1009 + j))
            if ok.sum() < 30 or ok.sum() < .25 * len(m) or np.linalg.norm(posed._log(E @ R0[i] @ R0[j].T)) > np.radians(10):
                return None
            return m[ok], E
        r = parallel(pair, todo, cpus(6),
                     lambda k: progress(40 + 40 * k / max(len(todo), 1), f"写真を照合しています（{k}/{len(todo)} 組）"))
        got = {ij: v for ij, v in zip(todo, r) if v is not None}
        if not got:
            raise SfmError("重なりのある写真の組が見つかりませんでした。写真の重なりが不足しているか、写真に記録されたカメラの向きが正しくない可能性があります。")
        return got

    def _solve_posed(self, xy, got, q0, progress):
        """斜めの写真を含むとき。記録されたカメラの向きと位置を初期値にして解く。"""
        flat = [geo.undistort(q0, v) for v in xy]
        R0, C0 = posed.start(self.photos)
        progress(80, "撮影位置と傾きを計算しています")
        use = geo.largest(len(xy), {k: len(v[0]) for k, v in got.items()})
        rng = np.random.default_rng(0)
        for last in (False, True):
            # つながりの弱い写真の集まりは、位置が正しく求まらない。一度解いてから確かめ、外して解き直す
            pos = -np.ones(len(xy), int)
            pos[use] = np.arange(len(use))
            sel = {k: v for k, v in got.items() if pos[k[0]] >= 0 and pos[k[1]] >= 0}
            R = posed.average(R0[use], {(pos[i], pos[j]): (v[1], min(len(v[0]), 300) / 100) for (i, j), v in sel.items()})
            cam, ft, tr = geo.build_tracks([len(v) for v in xy], {k: v[0] for k, v in sel.items()})
            ofs = np.cumsum([0] + [len(v) for v in xy])
            obs, und = [np.concatenate(v)[ofs[cam] + ft] for v in (xy, flat)]
            cam = pos[cam]
            sig = np.array([[max(self.photos[i].meta["sig"][0], .5)] * 2 + [max(self.photos[i].meta["sig"][1], .5)] for i in use])
            C, X, _ = posed.positions(R, C0[use], sig, cam, tr, und, self.px)
            k, new = self._thin(X[tr], tr, rng, max(20000, 400 * len(use)) if last else 150 * len(use))
            b = geo.Block(R, C, X[np.unique(tr[k])], cam[k], new, obs[k], self.px)
            b.intr, b.intr0 = q0.copy(), q0.copy()
            b.cpos, b.csig = C0[use], sig
            prior = FREE if self.lens is None else KNOWN
            steps = ((20, 60), (6, 15), (2, 5), (1, 2.5)) if last else ((20, 60), (4, 8))
            lo, hi = (86, 99) if last else (81, 86)
            for s, (sc, lim) in enumerate(steps):
                w = (hi - lo) / len(steps)
                b.adjust(sc, 25, prior, sub(progress, lo + s * w, lo + (s + 1) * w))
                b.prune(lim)
            if not last:
                use = use[posed.connected(b)]
                if len(use) < 3:
                    raise SfmError("写真同士をつなげることができませんでした。写真の重なりが不足している可能性があります。")
        b.cpos = b.csig = None
        s = 1 / (np.median(b.C[:, 2]) - np.median(b.X[:, 2]))
        b.transform(s, np.eye(3), -s * np.array([*b.C.mean(0)[:2], np.median(b.X[:, 2])]))
        return use, b

    @staticmethod
    def _thin(G, tr, rng, most):
        """点が多すぎるときは間引く。戻り値: 残す観測, 付け直した点の番号

        地上を升目に分け、升目ごとに同じ数ずつ、多くの写真に写る点から順に残す。
        全体から多く写る順に残すと、礫や舗装の点ばかりになり、斜面や樹木の点が失われる。
        """
        n = np.bincount(tr)
        if len(n) <= most:
            return slice(None), tr
        xy = np.column_stack([np.bincount(tr, G[:, 0]), np.bincount(tr, G[:, 1])]) / n[:, None]
        lo, hi = np.percentile(xy, [1, 99], axis=0)
        c = np.floor((xy - lo) / np.sqrt(np.prod(hi - lo) / (most / 8))).astype(np.int64)
        c = np.unique(c[:, 0] * 1000003 + c[:, 1], return_inverse=True)[1]
        o = np.lexsort((-(n + rng.random(len(n))), c))
        rank = np.empty(len(n), int)
        rank[o] = np.arange(len(n)) - np.searchsorted(c[o], c[o])
        keep = np.zeros(len(n), bool)
        keep[np.lexsort((-n, rank))[:most]] = True
        k = keep[tr]
        return k, np.unique(tr[k], return_inverse=True)[1]

    # ------------------------------------------------------------ 地図に合わせる
    def _need(self):
        if self.free is None:
            raise SfmError("写真合わせの結果がありません。先に「写真合わせを実行」を押してください。")

    def _positions(self, wkt, geoid):
        """GPSの位置を地図の座標に直す。戻り値: 位置(写真×3)、誤差。記録のない写真は誤差を極大にする。"""
        P, S = np.zeros((len(self.use), 3)), np.full((len(self.use), 3), 1e6)
        for k, i in enumerate(self.use):
            m = self.photos[i].meta
            if m.get("alt") is not None and "lon" in m:
                P[k] = m["lon"], m["lat"], m["alt"] - geoid
                S[k] = m["sig"][0], m["sig"][0], m["sig"][1]
        ok = S[:, 0] < 1e5
        if ok.any():
            P[ok, :2] = to_map(wkt, P[ok, :2])
            P[~ok] = P[ok].mean(0)
        return P, S, ok

    def by_gps(self, wkt, geoid=0.0, hold=()):
        """写真に記録された撮影位置で地図に合わせる。hold: 検証のため使わない写真(番号)。戻り値: 写真ごとの差"""
        self._need()
        P, S, ok = self._positions(wkt, geoid)
        ok &= ~np.isin(self.use, list(hold))
        if ok.sum() < 3:
            raise SfmError("位置情報のある写真が不足しています。3枚以上の写真に、位置情報が記録されている必要があります。")
        self.scale = point_scale(wkt, P[ok, :2].mean(0))
        self.origin = tuple(np.round(P[ok, :2].mean(0), -2))
        true = P.copy()
        P[:, :2] = (P[:, :2] - self.origin) / self.scale
        P[:, 2] -= geo.drop(P)
        b = copy.deepcopy(self.free)
        # 1コースだけだと3次元の合わせ込みは不安定なので、まず水平の向き・縮尺・位置だけを合わせる
        za, zb = [q[ok, :2] @ [1, 1j] for q in (b.C, P)]
        if np.ptp(np.abs(zb - zb.mean())) == 0 or np.abs(zb - zb.mean()).max() < 1:
            raise SfmError("写真に記録された位置が、ほぼ同じ場所に集中しています。位置情報では縮尺と向きを決定できないため、基準点を使用して地図に合わせてください。")
        q = ((zb - zb.mean()) * (za - za.mean()).conj()).sum() / (np.abs(za - za.mean()) ** 2).sum()
        s, w = abs(q), np.angle(q)
        Rz = geo.rodrigues([0, 0, w])[0]
        b.transform(s, Rz, np.zeros(3))
        b.transform(1.0, np.eye(3), np.median(P[ok] - b.C[ok], 0))
        S[~ok] = 1e6
        b.cpos, b.csig = P, S
        prior = FILM if not self.digital else FREE if self.lens is None else KNOWN
        for sc in (4.0, 1.0):
            b.adjust(sc, 60, prior)
        self.block, self.metric = b, True
        self.stats["calibrated"] = [float(v) for v in b.intr]
        d = b.C - P
        d[:, :2] *= self.scale
        return [dict(name=self.photos[i].name, used=bool(ok[k]), de=float(d[k, 0]), dn=float(d[k, 1]), dh=float(d[k, 2]))
                for k, i in enumerate(self.use) if true[k].any() and (ok[k] or i in hold)]

    def by_gcp(self, gcps, sig_xy, sig_z, calibrate=True, wkt="", gps=False):
        """基準点で地図に合わせ、基準点も含めて調整し直す。戻り値: 点ごとの残差"""
        self._need()
        pos = {int(p): i for i, p in enumerate(self.use)}
        seen = [(g, [(pos[i], uv) for i, uv in g.obs.items() if i in pos]) for g in gcps if g.role != "off"]
        ctl = [(g, o) for g, o in seen if g.role == "control" and len(o) >= 2]
        if len(ctl) < 3:
            raise SfmError("基準点が不足しています。2枚以上の写真で位置を指定した基準点が、3点以上必要です。")
        b = copy.deepcopy(self.free)

        def norm(o):
            c = [i for i, _ in o]
            return c, np.array([ph.full_to_norm(self.photos[self.use[i]], np.array([uv]), self.ratio)[0] for i, uv in o])
        W = np.array([[g.e, g.n, g.h] for g, _ in ctl], float)
        self.origin = tuple(np.round(W[:, :2].mean(0), -2))
        self.scale = point_scale(wkt, W[:, :2].mean(0)) if wkt else 1.0
        W[:, :2] = (W[:, :2] - self.origin) / self.scale
        W[:, 2] -= geo.drop(W)
        sv = np.linalg.svd(W[:, :2] - W[:, :2].mean(0))[1]
        if sv[1] < .08 * sv[0]:
            raise SfmError("基準点がほぼ一直線に並んでいるため、傾きを決定できません。写真の範囲全体に分散するように、基準点を追加してください。")
        P = np.array([b.triangulate(*norm(o))[0] for _, o in ctl])
        b.transform(*geo.similarity(P, W))
        if (b.C[:, 2] < W[:, 2].mean()).any():
            raise SfmError("計算した撮影位置が、地表より低くなりました。写真と地図で、異なる地点を指定している基準点がある可能性があります。基準点の位置を確認してください。")
        n0 = len(b.X)
        b.X = np.vstack([b.X, W])
        for q, (_, o) in enumerate(ctl):
            c, xy = norm(o)
            b.cam = np.concatenate([b.cam, c])
            b.pt = np.concatenate([b.pt, np.full(len(c), n0 + q)])
            b.xy = np.vstack([b.xy, xy])
            b.wobs = np.concatenate([b.wobs, np.full(len(c), .5)])
        b.gcp, b.gcp_xyz = n0 + np.arange(len(ctl)), W
        b.gcp_sig = np.tile([sig_xy, sig_xy, sig_z], (len(ctl), 1)).astype(float)
        cal = calibrate and len(ctl) >= 6
        if gps:                                   # 高さの基準の違い(楕円体高と標高)は、ずれの中央値で吸収する
            P, S, ok = self._positions(wkt, 0.0)
            P[:, :2] = (P[:, :2] - self.origin) / self.scale
            P[:, 2] -= geo.drop(P)
            P[:, 2] += np.median((b.C - P)[ok, 2]) if ok.any() else 0
            b.cpos, b.csig = P, np.hypot(S, [.02, .02, .03])
        prior = FIXED if not (cal or self.digital) else FILM if not self.digital else FREE if self.lens is None else KNOWN
        b.adjust(2.0, 60, prior)
        cal = cal or self.digital
        self.block, self.metric = b, True
        self.stats["calibrated"] = [float(v) for v in b.intr] if cal else None
        out = []
        for g, o in seen:                         # 残差は、写真だけから求めた位置と与えた座標の差
            if len(o) < 2:
                continue
            X, e = b.triangulate(*norm(o))
            d = X * [self.scale, self.scale, 1] - [g.e - self.origin[0], g.n - self.origin[1], g.h]
            d[2] += geo.drop(X)
            out.append(dict(name=g.name, role=g.role, de=float(d[0]), dn=float(d[1]), dh=float(d[2]),
                            px=float(e.max() * self.photos[self.use[o[0][0]]].size / self.stats["size"]), n=len(o)))
        return out

    # ------------------------------------------------------------ 他の写真での位置を予測
    def transfer(self, i, uv):
        """写真 i の1点が他の写真のどこに写るかを探す。{写真の番号: ((x, y), 相関)}"""
        self._need()
        pos = {int(p): k for k, p in enumerate(self.use)}
        if i not in pos:
            raise SfmError("表示中の写真は、撮影位置が求められていないため、基準点を登録できません。別の写真を選択してください。")
        b = self.free
        cams = self._cams(b)
        c = cams[pos[i]]
        xy = b.undistort(ph.full_to_norm(self.photos[i], np.array([uv], float), self.ratio))
        d = (geo.rays(xy) @ c.R)[0]
        tree = cKDTree(b.X[:, :2])
        z = 0.0
        for _ in range(8):
            P = c.C + d / -d[2] * (c.C[2] - z)
            r, k = tree.query(P[:2], 8)
            w = 1 / (r + 1e-4) ** 2
            z = .5 * z + .5 * float((b.X[k, 2] * w).sum() / w.sum())
        P = c.C + d / -d[2] * (c.C[2] - z)
        g = 1 / (c.f * c.w.sx)                     # 縮小画像1画素ぶんの地上の大きさ
        o = np.arange(-20, 21) * g
        ox, oy = np.meshgrid(o, -o)
        out = {i: ((float(uv[0]), float(uv[1])), 1.0)}
        ref = self._patch(c, *c.world_to_full(P[0] + ox, P[1] + oy, z))
        for q, k in zip(self.use, cams):
            if q == i:
                continue
            u, v = k.world_to_full(P[0], P[1], z)
            if not k.inside(u, v, .01):
                continue
            m = 14
            o2 = np.arange(-20 - m, 21 + m) * g
            ox2, oy2 = np.meshgrid(o2, -o2)
            U, V = k.world_to_full(P[0] + ox2, P[1] + oy2, z)
            s, dy, dx = _ncc_search(self._patch(k, U, V), ref)
            u, v = k.world_to_full(P[0] + (dx - m) * g, P[1] - (dy - m) * g, z)
            out[int(q)] = ((float(u), float(v)), float(s))
        return out

    @staticmethod
    def _patch(c, u, v):
        return ndi.map_coordinates(c.w.img.astype(np.float32),
                                   [(v - c.w.y0) * c.w.sy - .5, (u - c.w.x0) * c.w.sx - .5], order=1, mode="nearest")

    def _cams(self, b, work=None):
        w = work or self.work
        return [dense.Camera(b.R[k], b.C[k], b.intr, w[int(i)], self.photos[i], self.ratio)
                for k, i in enumerate(self.use)]

    # ------------------------------------------------------------ DSM・オルソ
    def gsd(self):
        b = self.block
        return float((np.median(b.C[:, 2]) - np.median(b.X[:, 2]))
                     / (np.median([p.size for p in self.photos]) * self.ratio))

    def dense_pairs(self, b, margin):
        """高さを計算する組。写真ごとに、4つの方向それぞれで最も条件のよい相手を選ぶ。"""
        z = float(np.median(b.X[:, 2]))
        if self.posed:
            half = self._half(margin)
            return posed.pairs(b.R, b.C, z, half, posed.usable(b.R, half))
        w, h = [np.median([(p.frame[2] - p.frame[0], p.frame[3] - p.frame[1]) for p in self.photos], 0)[k]
                / (np.median([p.size for p in self.photos]) * self.ratio) * (1 - 2 * margin) for k in (0, 1)]
        n = len(b.C)
        got = set()
        S = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                H = (b.C[i, 2] + b.C[j, 2]) / 2 - z
                v = b.R[i] @ (b.C[j] - b.C[i])
                bh = np.linalg.norm(v) / H
                tilt = float(b.R[i][2] @ b.R[j][2])              # 光軸の向きの差が大きい組は使わない
                over = max(0, 1 - abs(v[0]) / H / w) * max(0, 1 - abs(v[1]) / H / h)
                if over > .15 and bh > .1 and tilt > .9:
                    q = 0 if abs(v[0]) / w > abs(v[1]) / h else 1
                    S.setdefault((i, q, v[q] > 0), []).append((over * min(bh, .5), j))
        for (i, _, _), c in S.items():
            j = max(c)[1]
            got.add((min(i, j), max(i, j)))
        return sorted(got)

    def _half(self, margin=0.0):
        """画面の半分の大きさ(焦点距離を1とした値)"""
        p = self.photos[0]
        a, b, c, d = p.frame
        return tuple(.5 * (1 - 2 * margin) * v / p.size / self.ratio for v in (c - a, d - b))

    def build(self, dsm_path, ortho_path, wkt, dsm_res, ortho_res, size=2400, margin=.015, fill=15,
              single=False, balance=True, vertical="", progress=silent):
        """DSM とオルソを作って書き出す。"""
        self._need()
        if not self.metric:
            raise SfmError("縮尺が設定されていません。写真の位置情報または基準点を使用して、地図に合わせてください。")
        b = self.block
        n = len(self.use)
        if size == self.stats["size"]:
            work = self.work
        else:
            work = {}
            for k, i in enumerate(self.use):
                progress(4 * k / n, "写真を読み込んでいます")
                work[int(i)] = self.photos[i].working(size)
        cams = self._cams(b, work)
        zm = float(np.median(b.X[:, 2]))
        flat = np.nonzero(posed.usable(b.R, self._half(margin)))[0] if self.posed else np.arange(n)
        if len(flat) < 2:
            raise SfmError("DSMの計算に使用できる写真が不足しています。カメラが水平に近い向きの写真は、遠くまで写り込むため、DSMとオルソ画像には使用できません。真下、または真下に近い向きで撮影した写真を追加してください。")
        k = np.vstack([cams[i].corners(zm, margin) for i in flat])
        lo, hi = k.min(0), k.max(0)
        if self.posed:                             # 斜めの写真は遠くまで写るので、共通点のある範囲までにする
            q = b.X[b.pt[np.isin(b.cam, flat)], :2]
            m = .15 * (np.median(b.C[flat, 2]) - zm)
            lo, hi = np.maximum(lo, np.percentile(q, 1, 0) - m), np.minimum(hi, np.percentile(q, 99, 0) + m)
        box = (*(lo * self.scale), *(hi * self.scale))
        dg = product.Grid.around(box, dsm_res, self.origin)
        og = product.Grid.around(box, ortho_res, self.origin)
        if og.nx * og.ny > 4e8 or dg.nx * dg.ny > 1.5e8:
            raise SfmError("出力する画像が大きすぎるため、処理できません"
                           f"（オルソ画像 {og.nx}×{og.ny} 画素、DSM {dg.nx}×{dg.ny} 画素）。解像度の値を大きくしてください。")
        pairs = self.dense_pairs(b, margin)
        if not pairs:
            raise SfmError("高さの計算に使用できる写真の組がありません。写真の重なりが不足しているか、撮影位置の間隔が狭すぎる可能性があります。")
        H = np.median(b.C[flat, 2]) - zm
        obs = [b.pt[b.cam == i] for i in range(n)]

        def one(ij):
            i, j = ij
            t = np.intersect1d(obs[i], obs[j])
            z = b.X[t if len(t) >= 20 else slice(None), 2]
            lo, hi = np.percentile(z, [.5, 99.5])
            m = .12 * (hi - lo) + .01 * H
            r = dense.pair_points(cams[i], cams[j], lo - m, hi + m, margin)
            if r is None or len(r[0]) < 1000:
                return None
            P, c = r
            if self.posed:                         # 遠い所、地表をかすめるように見た所は精度が低いので使わない
                v = P - (cams[i].C + cams[j].C) / 2
                far = np.linalg.norm(v, axis=1)
                k = (far < 2.5 * H) & (-v[:, 2] > .4 * far) & np.isfinite(far)
                P, c = P[k], c[k]
                if len(P) < 1000:
                    return None
            P[:, 2] += geo.drop(P)
            P[:, :2] *= self.scale
            return product.Layer(P, np.maximum(c, .05) ** 2, dg)
        layers = parallel(one, pairs, cpus(4 if size <= 2400 else 2 if size <= 4000 else 1),
                          lambda k: progress(4 + 76 * k / len(pairs), f"高さを計算しています（{k}/{len(pairs)} 組）"))
        layers = [v for v in layers if v is not None]
        if not layers:
            raise SfmError("高さを求められた範囲がありませんでした。写真が不鮮明であるか、水面などの模様のない範囲だけが写っている可能性があります。")
        progress(81, "計算した高さをDSMに統合しています")
        unit = H / (self.stats["size"] if size < self.stats["size"] else min(size, np.median([p.size for p in self.photos]))) \
            / self.ratio / .45
        dsm, dev = product.fuse(layers, dg, unit)
        del layers
        used = len(pairs)
        dsm = product.despike(dsm)
        full = product.fill_far(dsm)
        out = product.fill_small(dsm, fill)
        got, filled = float(np.isfinite(dsm).sum()), float(np.isfinite(out).sum())
        meta = {"AREA_OR_POINT": "Area", "SOFTWARE": "FG Orthophoto Maker",
                "SOURCE": "aerial photo SfM (not LiDAR); surface model including trees and buildings",
                "VERTICAL_DATUM": vertical or "unknown"}
        info = dict(pairs=used, dev50=float(np.median(dev)) if len(dev) else None,
                    dev90=float(np.percentile(dev, 90)) if len(dev) else None,
                    filled=1 - got / max(filled, 1))
        progress(86, "DSMを書き込んでいます")
        if dsm_path:
            product.write(dsm_path, [out], dg, self.origin, wkt, -9999.0, meta)
        if ortho_path:
            progress(88, "オルソ画像を作成しています")
            color = any(self.photos[i].is_color for i in self.use)
            ex = self.extra
            near = ndi.distance_transform_edt(~np.isfinite(out)) * dsm_res < (.04 if self.posed else .25) * H
            im, al = product.orthophoto([cams[i] for i in flat], full, dg, og, margin, single, balance, color, self.scale, near,
                                        sub(progress, 88, 98), ex)
            progress(98, "オルソ画像を書き込んでいます")
            product.write(ortho_path, im, og, self.origin, wkt, None, {**meta, **product.extra_meta(ex)}, al)
            info["extra"] = product.extra_check(ex, im, al, [self.photos[self.use[i]] for i in flat])
        progress(100, "計算が完了しました")
        return info

    def slope(self, dsm_path, res, path, line=None, top=None, angle=None, view=None, window=None, balance=True, progress=silent):
        """斜面に正対した向きなど、指定した角度の面へ写真を投影する。

        line, top: 斜面の下端の線の両端と、上端の地点(地図座標)。angle: 角度。None なら DSM から求める
        view: 見る向き (基準の地点, 方位, 角度)。window: 見ている面の上での範囲。line と組み合わせると、その斜面だけを対象にする
        """
        self._need()
        meta = {"SOFTWARE": "FG Orthophoto Maker", "SOURCE": "orthographic projection onto an inclined plane"}
        area = oblique.Plane(*line, top, 0) if line else None
        plane = oblique.Plane.view(*view) if view else area
        return oblique.render(self._cams(self.block), self.origin, self.scale, dsm_path, plane, res, path,
                              view[2] if view else angle, balance, color=any(self.photos[i].is_color for i in self.use), meta=meta,
                              progress=progress, window=None if line else window, region=area if view else None, ex=self.extra)

    @property
    def extra(self):
        """温度などの追加のバンドの出力のしかた"""
        return product.extra_info([self.photos[i] for i in self.use])

    def cameras(self):
        """撮影位置と傾き(度)。κ は写真の上方向の、地図の北からの時計回りの角。"""
        b, out = self.block, []
        for k, i in enumerate(self.use):
            R = b.R[k]
            up = R[1]
            out.append(dict(name=self.photos[i].name, e=b.C[k, 0] * self.scale + self.origin[0],
                            n=b.C[k, 1] * self.scale + self.origin[1],
                            h=b.C[k, 2] + float(geo.drop(b.C[k])),
                            tilt=float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))),
                            kappa=float(np.degrees(np.arctan2(up[0], up[1])) % 360)))
        return out


def _srs(wkt):
    a, b = osr.SpatialReference(), osr.SpatialReference()
    a.ImportFromEPSG(4326)
    b.ImportFromWkt(wkt)
    for s in (a, b):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return a, b


def to_map(wkt, lonlat):
    a, b = _srs(wkt)
    return np.array(osr.CoordinateTransformation(a, b).TransformPoints(np.asarray(lonlat, float).tolist()))[:, :2]


def point_scale(wkt, xy):
    """地図の縮尺係数(地図上の長さ ÷ 実際の長さ)。平面直角座標系で0.9999前後、UTMで0.9996前後。"""
    a, b = _srs(wkt)
    d = 500.0
    p = [[xy[0] - d, xy[1]], [xy[0] + d, xy[1]], [xy[0], xy[1] - d], [xy[0], xy[1] + d]]
    q = np.radians(np.array(osr.CoordinateTransformation(b, a).TransformPoints(p))[:, :2])
    A, e2 = 6378137.0, .00669438
    la = q[:, 1].mean()
    w = 1 - e2 * np.sin(la) ** 2
    M, N = A * (1 - e2) / w ** 1.5, A / np.sqrt(w)
    L = [np.hypot((q[i + 1, 0] - q[i, 0]) * N * np.cos(la), (q[i + 1, 1] - q[i, 1]) * M) for i in (0, 2)]
    return float(2 * d / np.mean(L))


def _ncc_search(big, ref):
    """ref が big のどこに最もよく合うか。(相関, 行, 列) 列・行は小数。"""
    h, w = ref.shape
    v = np.lib.stride_tricks.sliding_window_view(big, (h, w))
    a = ref - ref.mean()
    m = v.mean((2, 3))
    sd = np.sqrt(np.maximum((v ** 2).mean((2, 3)) - m ** 2, 1e-6))
    c = np.einsum("ijkl,kl->ij", v, a) / (h * w) / sd / max(ref.std(), 1e-3)
    i, j = np.unravel_index(c.argmax(), c.shape)
    y, x = float(i), float(j)
    if 0 < i < c.shape[0] - 1:
        q = c[i - 1, j] + c[i + 1, j] - 2 * c[i, j]
        y += .5 * (c[i - 1, j] - c[i + 1, j]) / q if q < 0 else 0
    if 0 < j < c.shape[1] - 1:
        q = c[i, j - 1] + c[i, j + 1] - 2 * c[i, j]
        x += .5 * (c[i, j - 1] - c[i, j + 1]) / q if q < 0 else 0
    return c[i, j], y, x


# ---------------------------------------------------------------- 保存と読み込み
def save(path, project, gcps, extra):
    """写真合わせの結果と基準点を1つのファイルに保存する。"""
    b = project.free
    d = dict(version=1, ratio=project.ratio, extra=extra,
             photos=[dict(path=p.path, frame=list(p.frame), auto=p.auto) for p in project.photos],
             gcps=[dict(name=g.name, e=g.e, n=g.n, h=g.h, role=g.role, obs={str(k): list(v) for k, v in g.obs.items()})
                   for g in gcps])
    arr = {}
    if b is not None:
        d["stats"], d["px"] = project.stats, project.px
        d["off"] = sorted([int(i), int(j)] for i, j in project.off)
        arr = dict(intr=b.intr, use=project.use, R=b.R, C=b.C, X=b.X, cam=b.cam, pt=b.pt, xy=b.xy)
        if project.match:                            # 使わない組を変えて計算し直すときに使う
            q = list(project.match.items())
            arr.update(f_n=[len(v) for v in project.xy], f_xy=np.concatenate(project.xy).astype(np.float32), m_ij=[k for k, _ in q],
                       m_n=[len(m) for _, (m, _) in q], m_idx=np.concatenate([m for _, (m, _) in q]).astype(np.int32))
            if q[0][1][1] is not None:
                arr["m_E"] = np.array([E for _, (_, E) in q])
        m = project.block
        if project.metric:                          # 地図に合わせた結果も残し、続きから再開できるようにする
            d["map"] = dict(origin=[float(v) for v in project.origin], scale=float(project.scale))
            arr.update({"map_" + k: getattr(m, k) for k in ("intr", "R", "C", "X", "cam", "pt", "xy")})
    tmp = path + ".tmp"                             # 途中で止まっても、前の内容が壊れないようにする
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=np.array(json.dumps(d, ensure_ascii=False)), **arr)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def load(path, progress=silent):
    """戻り値: Project, 基準点, その他の設定"""
    try:
        z = np.load(path, allow_pickle=False)
        d = json.loads(str(z["meta"]))
    except Exception:
        raise SfmError("プロジェクトファイルを読み込めません。このプラグインで保存したファイルではないか、ファイルが壊れている可能性があります。")
    photos = []
    for q in d["photos"]:
        p = q["path"]
        if not os.path.exists(p):                   # フォルダごと移動した場合
            p = os.path.join(os.path.dirname(path), os.path.basename(p.replace("\\", "/")))
        o = ph.Photo(p)
        o.frame, o.auto = tuple(q["frame"]), q["auto"]
        photos.append(o)
    pr = Project(photos, d["ratio"], 1.0)
    pr.ratio = d["ratio"]
    if "R" in z.files:
        pr.px, pr.stats, pr.use = d["px"], d["stats"], z["use"]
        pr.stats["per_photo"] = {int(k): v for k, v in pr.stats["per_photo"].items()}
        pr.off = {tuple(q) for q in d.get("off", [])}
        if "f_xy" in z.files:
            pr.xy = np.split(z["f_xy"].astype(float), np.cumsum(z["f_n"])[:-1])
            E = z["m_E"] if "m_E" in z.files else [None] * len(z["m_ij"])
            pr.match = {(int(i), int(j)): (m, e) for (i, j), m, e in zip(z["m_ij"], np.split(z["m_idx"].astype(int), np.cumsum(z["m_n"])[:-1]), E)}
        pr.free = pr.block = geo.Block(z["R"], z["C"], z["X"], z["cam"], z["pt"], z["xy"], d["px"])
        if "intr" in z.files:
            pr.free.intr = z["intr"].copy()
            if pr.lens is not None:
                pr.free.intr0 = np.asarray(pr.lens, float)
        if "map" in d:
            pr.block = geo.Block(*(z["map_" + k] for k in ("R", "C", "X", "cam", "pt", "xy")), d["px"])
            pr.block.intr = z["map_intr"].copy()
            pr.origin, pr.scale, pr.metric = tuple(d["map"]["origin"]), d["map"]["scale"], True
        for k, i in enumerate(pr.use):
            progress(100 * k / len(pr.use), "写真を読み込んでいます")
            pr.work[int(i)] = photos[i].working(pr.stats["size"])
    out = []
    for g in d["gcps"]:
        q = Gcp(g["name"], g["e"], g["n"], g["h"], g["role"])
        q.obs = {int(k): tuple(v) for k, v in g["obs"].items()}
        out.append(q)
    return pr, out, d["extra"]
