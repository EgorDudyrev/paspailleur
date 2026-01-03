"""Helper module to visualise pattern values"""
import math
from collections.abc import Iterable, Collection

from matplotlib import pyplot as plt


def plot_wordcloud(
        ax: plt.Axes,
        texts: Iterable[str],
        background_texts: Iterable[str],
        random_state: int, scale_font_with_length: bool
) -> None:
    """Visualise the pattern via WordCloud """
    from wordcloud import WordCloud
    wc = WordCloud(background_color="white", repeat=False, random_state=random_state)
    freqs = {
        item: 1 / len(item)
        if scale_font_with_length else 1
        for item in background_texts
    }
    wc.generate_from_frequencies(freqs)
    activated = {f"{item}" for item in texts}
    wc.layout_ = [entry[:-1] + (entry[-1] if entry[0][0] in activated else 'lightgray',) for entry in wc.layout_]

    ax.axis('off')
    ax.imshow(wc, interpolation="bilinear")


def plot_rectangles(
        ax: plt.Axes,
        texts: Collection[str], n_vals_per_row: int,
        colors: list, hatches: list, fills: list[bool],
):
    ax.set_xlim((0, n_vals_per_row))
    ax.set_ylim((0, math.ceil(len(texts) / n_vals_per_row)))
    ax.set_xticks([]); ax.set_yticks([])
    ax.axis('off')

    for i, v in enumerate(texts):
        x, y = i % n_vals_per_row, i // n_vals_per_row
        rect = plt.Rectangle((x, y), 1, 1, color=colors[i],
                             hatch=hatches[i], fill=fills[i])
        ax.add_patch(rect)
        ax.text(x + 0.5, y + 0.5, v, ha='center', va='center')