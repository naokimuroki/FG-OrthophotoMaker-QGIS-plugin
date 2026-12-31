# -*- coding: utf-8 -*-
"""共通の例外と進捗。"""


import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


class SfmError(Exception):
    """利用者にそのまま見せる文を持つエラー。"""


class Cancelled(Exception):
    pass


def sub(progress, lo, hi):
    """進捗(0〜100)を、全体のうち lo〜hi の区間に割り当てる。"""
    def f(p, msg=None):
        progress(lo + (hi - lo) * p / 100.0, msg)
    return f


def silent(_p, _m=None):
    pass


def parallel(fn, items, workers, tick):
    """fn を並列に実行し、items の順の結果を返す。tick(終わった数) は呼び出し元で動くので、中止もできる。"""
    items = list(items)
    ex = ThreadPoolExecutor(max(1, workers))
    try:
        fs = [ex.submit(fn, i) for i in items]
        left = set(fs)
        while left:
            tick(len(fs) - len(left))
            done, left = wait(left, .3, FIRST_COMPLETED)
            for f in done:
                f.result()                       # 失敗はここで伝える
        return [f.result() for f in fs]
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def cpus(most):
    """画面の操作のために1つ残す"""
    return min(max((os.cpu_count() or 2) - 1, 1), most)
