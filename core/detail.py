# -*- coding: utf-8 -*-
"""3Dモデルに、元の写真を貼り付ける。

表示中の画素ごとに地表の位置を求め、それを正面に近い向きから大きく写した写真の色を取る。
斜め画像の作成と同じ選び方なので、出力される画像に近い見え方になる。
"""
import threading
from collections import OrderedDict

import numpy as np
from scipy import ndimage as ndi

from .common import cpus, parallel
from .geometry import drop

STEP = 8                       # 写真を選ぶときの間隔(画素)
MOST = 24                      # 1画面に使う写真の数
KEEP = 4e8                     # 読み込んだ写真を残しておく量(バイト)


class Painter:
    def __init__(self, project):
        self.cams = project._cams(project.block)
        self.origin, self.scale = project.origin, project.scale
        self.cache, self.lock = OrderedDict(), threading.Lock()

    def _uv(self, c, P):
        x, y = (P[..., 0] - self.origin[0]) / self.scale, (P[..., 1] - self.origin[1]) / self.scale
        return c.world_to_full(x, y, P[..., 2] - drop(np.stack([x, y], -1)))

    def _place(self, c):
        return np.array([c.C[0] * self.scale + self.origin[0], c.C[1] * self.scale + self.origin[1], c.C[2]])

    def _read(self, c, box, k):
        """写真のうち box(左, 上, 右, 下)を、1/k の大きさで読む。戻り値: 画像、左上の位置、縮小の倍率"""
        p = c.photo
        w, h = max(p.width // k, 2), max(p.height // k, 2)
        if w * h > 4e7:                                       # 大きなスキャン画像は、必要な所だけを読む
            x0, y0 = max(int(box[0]) - 2, 0), max(int(box[1]) - 2, 0)
            x1, y1 = min(int(box[2]) + 3, p.width), min(int(box[3]) + 3, p.height)
            ow, oh = max((x1 - x0) // k, 2), max((y1 - y0) // k, 2)
            return p.read(x0, y0, x1 - x0, y1 - y0, ow, oh, True), x0, y0, ow / (x1 - x0), oh / (y1 - y0)
        key = p.path, k
        with self.lock:
            a = self.cache.get(key)
            if a is not None:
                self.cache.move_to_end(key)
        if a is None:
            a = p.read(0, 0, p.width, p.height, w, h, True)
            with self.lock:
                self.cache[key] = a
                while sum(v.nbytes for v in self.cache.values()) > KEEP and len(self.cache) > 1:
                    self.cache.popitem(last=False)
        return a, 0, 0, w / p.width, h / p.height

    def _clear(self, P, C, model):
        """地点から撮影位置までの間に、遮るものがないか"""
        d = C - P
        f = np.clip((model.hi - P[:, 2]) / np.maximum(d[:, 2], 1e-6), 0, 1)
        ok, tol = np.ones(len(P), bool), max(.3, 3 * model.res)
        for k in range(1, 25):
            X = P + (f * (k / 24) ** 1.5)[:, None] * d
            h = model.height(X[:, 0], X[:, 1])
            ok &= ~(X[:, 2] < h - tol)
        return ok

    def paint(self, img, idx, world, model, az, tilt, pivot, mpp, tick):
        """img: オルソ画像の色で描いた画面。写真の色に置き換えて返す。tick: 中止の確認に呼ぶ"""
        H, W = idx.shape
        on = idx >= 0
        if on.sum() < 100:
            return img
        u, v, n = model.axes(az, tilt)
        dep = np.zeros((H, W), np.float32)
        dep[on] = (world(idx[on]) - pivot) @ n
        tick()
        # 升目の境の段差をならす。輪郭をまたいで混ざらないよう、近い深さだけを平均する
        a, w = np.zeros_like(dep), np.zeros_like(dep)
        lim = max(1.5 * model.res, 2 * mpp)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q, o = np.roll(dep, (dy, dx), (0, 1)), np.roll(on, (dy, dx), (0, 1))
                k = o & (np.abs(q - dep) < lim)
                a += np.where(k, q, 0)
                w += k
        dep = np.where(w > 0, a / np.maximum(w, 1), dep)
        sx, sy = (np.arange(W) + .5 - W / 2) * mpp, (H / 2 - np.arange(H) - .5) * mpp

        def point(j, i):
            return pivot + sx[i][..., None] * u + sy[j][..., None] * v + dep[j, i][..., None] * n
        j, i = [t.ravel() for t in np.meshgrid(np.arange(STEP // 2, H, STEP), np.arange(STEP // 2, W, STEP), indexing="ij")]
        shape = len(range(STEP // 2, H, STEP)), len(range(STEP // 2, W, STEP))
        k0 = np.nonzero(on[j, i])[0]
        P = point(j[k0], i[k0])
        if len(P) < 5:
            return img
        S, C = np.zeros((len(self.cams), len(P)), np.float32), [self._place(c) for c in self.cams]
        for q, c in enumerate(self.cams):
            x, y = self._uv(c, P)
            d = C[q] - P
            L = np.linalg.norm(d, axis=1)
            rad = np.maximum(np.abs(x - c.cx), np.abs(y - c.cy)) / (c.photo.size / 2)
            S[q] = np.where(c.inside(x, y, .015), np.clip(d @ n / L, 0, 1) / L * c.f * np.clip((1 - np.nan_to_num(rad, nan=1)) / .15, .2, 1), 0)
        tick()
        known = np.zeros(len(self.cams), bool)
        top = np.maximum(S.max(0), 1e-12)
        cur, use = np.zeros(len(P), np.float32), []
        while len(use) < MOST:                                # 見えている範囲を、少ない枚数でよく覆う写真から順に選ぶ
            gain = np.maximum((S / top) ** 2 - cur, 0).sum(1)
            gain[use] = 0
            q = int(gain.argmax())
            if gain[q] < .004 * len(P):
                break
            if not known[q]:                                  # 選ばれそうな写真だけ、地表などに隠れていないかを確かめる
                known[q] = True
                k = np.nonzero(S[q] > 0)[0]
                S[q, k] *= self._clear(P[k], C[q], model)
                top = np.maximum(S.max(0), 1e-12)
                tick()
                continue
            use.append(q)
            cur = np.maximum(cur, (S[q] / top) ** 2)
        if not use:
            return img
        T = S[use]
        best = np.where(T.max(0) > 0, T.argmax(0), -1)
        out, ws = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
        jobs = []
        for r, q in enumerate(use):
            m = np.zeros(shape, np.float32)
            m.ravel()[k0[best == r]] = 1
            g = ndi.gaussian_filter(m, 1.2)
            ok = np.zeros(shape, np.float32)
            ok.ravel()[k0] = T[r] > 0
            g = g * ok
            if g.max() < .02:
                continue
            c = self.cams[q]
            x, y = self._uv(c, P[T[r] > 0])
            k = max(int(np.median(T[r][T[r] > 0]) * mpp), 1)   # 画面の1画素が、写真の何画素にあたるか
            jobs.append((r, q, g, (x.min() - 60, y.min() - 60, x.max() + 60, y.max() + 60), 1 if k < 2 else 2 if k < 4 else 4 if k < 8 else 8))
        base = img.astype(np.float32)

        def one(job):
            r, q, g, box, k = job
            c = self.cams[q]
            a, x0, y0, fx, fy = self._read(c, box, k)
            jj = ndi.map_coordinates(g, [np.clip((np.arange(H) - STEP // 2) / STEP, 0, shape[0] - 1)[:, None] + np.zeros((1, W)),
                                         np.clip((np.arange(W) - STEP // 2) / STEP, 0, shape[1] - 1)[None] + np.zeros((H, 1))],
                                     order=1, output=np.float32)
            j, i = np.nonzero((jj > .01) & on)
            x, y = self._uv(c, point(j, i))
            ok = c.inside(x, y, .01)
            j, i, x, y = j[ok], i[ok], x[ok], y[ok]
            co = [(y - y0) * fy - .5, (x - x0) * fx - .5]
            t = np.stack([ndi.map_coordinates(a[..., b], co, order=1, mode="nearest", output=np.float32) for b in range(3)], -1)
            w = jj[j, i]
            if len(t) > 200:                                  # 写真ごとの明るさの違いを、オルソ画像の明るさに合わせる
                t *= np.clip((base[j, i].mean() + 5) / (t.mean() + 5), .6, 1.7)
            return j, i, t, w
        for r in parallel(one, jobs, cpus(4), lambda _: tick()):
            j, i, t, w = r
            out[j, i] += t * w[:, None]
            ws[j, i] += w
        tick()
        k = ws > .02
        res = img.copy()
        res[k] = np.clip(out[k] / ws[k][:, None], 0, 255).astype(np.uint8)
        return res
