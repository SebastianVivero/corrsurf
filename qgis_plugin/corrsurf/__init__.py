# CorrSurf - Copyright (C) 2026 Sebastián Vivero
# SPDX-License-Identifier: GPL-3.0-or-later
"""CorrSurf QGIS plugin: feature tracking by image correlation."""


def classFactory(iface):  # noqa: N802 - QGIS API name
    from .plugin import CorrSurfPlugin

    return CorrSurfPlugin(iface)
