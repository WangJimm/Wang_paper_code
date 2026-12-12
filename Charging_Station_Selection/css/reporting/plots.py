"""CSS 訓練／評估圖表輸出工具。"""

from __future__ import annotations

import matplotlib.pyplot as plt


def simple_plot(x, xlabel = "Episode", ylabel = "Reward", filename = "tmp123.png"):
    """把指定數列繪成圖檔並釋放繪圖資源。"""
    plt.figure()
    plt.plot(x)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(filename)
    plt.close()
