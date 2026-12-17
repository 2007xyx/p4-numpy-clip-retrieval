"""用无界面的 Matplotlib 后端绘图，柱子保持数据库行序。"""
from io import BytesIO
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


def score_chart(scores, winner):
    n = len(scores)
    fig = Figure(figsize=(max(9.1, n * 0.74), 2.6), dpi=160, facecolor="white")
    ax = fig.add_axes([0.055, 0.145, 0.94, 0.84])
    best, ink = "#087966", "#425553"
    labels = [f"{i+1:02}" for i in range(n)]
    # 柱高从零开始，保留可能出现的负余弦值。
    ax.set_xlim(-0.58, n - 0.42)
    ax.set_ylim(min(0, float(min(scores))-0.12), max(0.15, float(max(scores))+0.12))
    ax.set_xticks(range(n), labels)
    ax.tick_params(axis="both", length=0, labelsize=12, colors=ink, pad=5)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color="#e2ebe8", linewidth=.8)
    ax.axhline(0, color="#a6bab6", linewidth=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, score in enumerate(scores):
        color = best if i == winner else "#b5d7d0"
        ax.bar(i, score, width=.64, color=color)
        up = score >= 0
        ax.annotate(f"{score:.3f}", (i, score), xytext=(0, 4 if up else -4),
                    textcoords="offset points", ha="center", va="bottom" if up else "top",
                    fontsize=11.5, color=best if i == winner else ink,
                    weight="bold" if i == winner else "normal")
    output = BytesIO()
    FigureCanvasAgg(fig).print_png(output)
    return output.getvalue()
