"""rp.graph 套件公開介面：集中匯出本層功能，供上層模組使用。

Stable, lazily loaded public API for graph construction and snapshots.
"""

from __future__ import annotations

from importlib import import_module


_FEATURE_EXPORTS = {
    "DECAY",
    "FLOOR",
    "VALID_EDGE_FEATURE_MODES",
    "dynamic_node_feature_update",
    "get_edge_index_v2",
    "prepare_static",
    "collect_dynamic_edge_traveltime",
    "build_data_runtime",
    "build_dynamic_features",
}
_SNAPSHOT_EXPORTS = {"freeze_pyg_data"}

__all__ = sorted(_FEATURE_EXPORTS | _SNAPSHOT_EXPORTS)


def __getattr__(name: str):
    """按需載入套件公開符號，避免匯入時立即載入所有大型相依套件。"""
    if name in _FEATURE_EXPORTS:
        return getattr(import_module(".features", __name__), name)
    if name in _SNAPSHOT_EXPORTS:
        return getattr(import_module(".snapshots", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
