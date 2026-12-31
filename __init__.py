# -*- coding: utf-8 -*-


def classFactory(iface):
    from .plugin import OrthophotoMaker
    return OrthophotoMaker(iface)
