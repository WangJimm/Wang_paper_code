"""css.legacy 套件公開介面：集中匯出本層功能，供上層模組使用。

Deprecated implementations retained for result compatibility.
"""

from .dijkstra import dijkstra_sim

__all__ = ["dijkstra_sim"]
