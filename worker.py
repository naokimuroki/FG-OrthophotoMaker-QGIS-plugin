# -*- coding: utf-8 -*-
"""時間のかかる計算を、画面を止めずに実行する。"""
import time
import traceback

from qgis.PyQt.QtCore import QThread, pyqtSignal

from .core.common import Cancelled, SfmError


class Worker(QThread):
    progress = pyqtSignal(int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str, str)       # 利用者向けの文、詳細

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn, self.stop, self._t, self._m = fn, False, 0, ""

    def cancel(self):
        self.stop = True

    def _progress(self, pct, msg=None):
        if self.stop:
            raise Cancelled()
        t = time.monotonic()
        if t - self._t > .15 or (msg and msg != self._m):
            self._t, self._m = t, msg or self._m
            self.progress.emit(int(pct), self._m)

    def run(self):
        try:
            r = self.fn(self._progress)
        except Cancelled:
            self.failed.emit("", "")
        except SfmError as e:
            self.failed.emit(str(e), "")
        except MemoryError:
            self.failed.emit("メモリが不足したため、処理を中止しました。「高さの計算に使用する画像サイズ」を小さくするか、解像度の値を大きくしてください。", "")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}", traceback.format_exc())
        else:
            self.succeeded.emit(r)
