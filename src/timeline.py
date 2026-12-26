"""Draw the two original requests and the longer request on the same clock."""

from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt


def timeline():
    fig, ax = plt.subplots(figsize=(7, 1.54))
    ax.set(xlim=(-23.5, 24.6), ylim=(-0.55, 2.82))
    ax.axis("off")
    target = "#943715"

    def block(start, y, length, label, fill, ink, outline):
        ax.add_patch(
            Rectangle(
                (start + 0.06, y - 0.31),
                length - 0.12,
                0.62,
                facecolor=fill,
                edgecolor=outline,
                linewidth=0.55,
            )
        )
        ax.text(start + length / 2, y, label, color=ink, ha="center", va="center", fontsize=8.5)

    for y, label in enumerate(
        ["07:00  Longer request", "07:00  After pause", "23:00  Original"]
    ):
        ax.text(-23.4, y, label, va="center", fontsize=9, fontweight="bold")
        block(-8.8, y, 8.8, "256 readings", "#26567b", "white", "#26567b")
        if y == 2:
            block(0, y, 16, "Forecast steps 1–16", "#cee7dc", "#174536", "#70a38e")
        else:
            block(0, y, 8, "8 missing", "#efeff1", "#41434b", "#a1a3a8")
            block(8, y, 8, "Steps 1–8", "#cee7dc", "#174536", "#70a38e")
        if y == 0:
            block(16, y, 8, "Steps 9–16", "white", "#495460", "#929eaa")

    ax.plot([16, 16], [-0.37, 2.47], color=target, linewidth=1.6)
    for x, label in [(0, "Last reading"), (8, "07:00"), (16, "15:00 target")]:
        ax.text(
            x,
            2.55,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            color=target if x == 16 else "#333333",
        )
    return fig
