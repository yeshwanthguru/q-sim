"""Decision-rule flowchart (fig11): when to call a quantum planner in the control loop."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(9, 5.6))
ax.set_xlim(0, 10); ax.set_ylim(-0.2, 6.4); ax.axis("off")

def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec="#333333", lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=9)

def arrow(x0, y0, x1, y1, label=None, dx=0.08, dy=0.12):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.1))
    if label:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, label, fontsize=8.5, color="#222222")

Q, A, S = "#dbe9f6", "#e3f1dc", "#f8e0d8"
box(5, 5.8, 5.4, 0.7, "Measure QPU round-trip latency $L$ and batch duration $T$", Q)
box(5, 4.6, 4.4, 0.8, "Is the quantum call blocking?\n($L$ more than about 10-30% of $T$)", Q)
box(1.9, 3.3, 3.2, 0.9, "Do not block: use the greedy\nplanner while the call is pending", S)
box(5.8, 3.3, 3.0, 0.8, "Asynchronous mode.\nQueue type?", Q)
box(3.5, 1.7, 3.2, 1.0, "Serial queue:\nlookahead does not help once\n$L \\gtrsim T$ - skip the call", S)
box(8.1, 1.7, 3.2, 1.0, "Parallel queue:\nlookahead depth $D \\gtrsim L/T$", A)
box(8.1, 0.35, 3.8, 0.6, "Expected gain only about 10-12% of total time", A)
arrow(5, 5.45, 5, 5.0)
arrow(3.9, 4.35, 2.4, 3.75, "yes", dx=-0.4, dy=0.05)
arrow(6.1, 4.35, 5.9, 3.7, "no", dx=0.15, dy=0.0)
arrow(5.0, 2.95, 3.9, 2.2, "serial", dx=-0.45, dy=0.0)
arrow(6.7, 2.95, 7.7, 2.2, "parallel", dx=0.55, dy=0.0)
arrow(8.1, 1.2, 8.1, 0.65)
fig.tight_layout()
fig.savefig("figures/fig11_decision_rule.png", dpi=200)
