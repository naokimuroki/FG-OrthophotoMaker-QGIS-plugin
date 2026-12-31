# -*- coding: utf-8 -*-
"""国土地理院の標高タイルから、1点の標高を調べる。精度の高い順に探す。"""
import json
import math

from qgis.core import QgsBlockingNetworkRequest
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtGui import QImage
from qgis.PyQt.QtNetwork import QNetworkRequest

SOURCES = [("DEM1A", "dem1a_png", 17), ("DEM5A", "dem5a_png", 15), ("DEM5B", "dem5b_png", 15),
           ("DEM5C", "dem5c_png", 15), ("DEM10B", "dem_png", 14)]
_cache = {}


def _tile(key, z, x, y):
    k = key, z, x, y
    if k not in _cache:
        r = QgsBlockingNetworkRequest()
        req = QNetworkRequest(QUrl(f"https://cyberjapandata.gsi.go.jp/xyz/{key}/{z}/{x}/{y}.png"))
        e = r.get(req)
        c = r.reply().attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if e != QgsBlockingNetworkRequest.ErrorCode.NoError and c != 404:
            raise OSError(r.errorMessage())
        img = QImage.fromData(r.reply().content()) if e == QgsBlockingNetworkRequest.ErrorCode.NoError else QImage()
        _cache[k] = None if img.isNull() else img
    return _cache[k]


def _value(key, z, px, py):
    img = _tile(key, z, px // 256, py // 256)
    if img is None:
        return None
    c = img.pixelColor(px % 256, py % 256)
    v = c.red() * 65536 + c.green() * 256 + c.blue()
    if v == 1 << 23 or c.alpha() == 0:
        return None
    return (v if v < 1 << 23 else v - (1 << 24)) * .01


def elevation(lon, lat):
    """(標高, 使ったDEM)。見つからなければ (None, "")。通信できなければ OSError。"""
    s = math.sin(math.radians(lat))
    for name, key, z in SOURCES:
        n = 256 * 2 ** z
        x = (lon + 180) / 360 * n - .5
        y = (.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n - .5
        i, j = math.floor(x), math.floor(y)
        v = [_value(key, z, i + a, j + b) for b in (0, 1) for a in (0, 1)]
        if None in v:
            continue
        fx, fy = x - i, y - j
        return ((v[0] * (1 - fx) + v[1] * fx) * (1 - fy) + (v[2] * (1 - fx) + v[3] * fx) * fy), name
    return None, ""


def geoid(lon, lat):
    """楕円体高から標高に直すときに引く値(ジオイド2024、国土地理院の計算サイト)"""
    r = QgsBlockingNetworkRequest()
    u = "https://vldb.gsi.go.jp/sokuchi/surveycalc/geoid/calcgh/cgi/geoidcalc.pl"
    e = r.get(QNetworkRequest(QUrl(f"{u}?outputType=json&latitude={lat:.8f}&longitude={lon:.8f}")))
    if e != QgsBlockingNetworkRequest.ErrorCode.NoError:
        raise OSError(r.errorMessage())
    try:
        o = json.loads(bytes(r.reply().content()).decode("utf-8"))["OutputData"]
        return float(o["geoidHeight"]) + float(o["HeightReferenceConversion"])
    except (KeyError, TypeError, ValueError):
        raise OSError("取得したデータを読み取れませんでした。")
