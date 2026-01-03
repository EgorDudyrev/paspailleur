"""Helper module to visualise pattern values"""
import math
from collections.abc import Iterable, Collection
from typing import Literal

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


def plot_interval_bar(
        lower_bound: float, is_lower_bound_closed: bool,
        upper_bound: float, is_upper_bound_closed: bool,
        pattern_text: str,
        ax: plt.Axes = None, face_color='lightblue',
        xlim: tuple[float, float] = None,
        text_loc: Literal['auto', 'left', 'right', 'center', None]='auto',
        edge_linewidth=2, edge_linestyles: tuple[str, str] = ('--', '-'),
) -> None:
    """Visualise the pattern via matplotlib.pyplot"""
    def calc_xlim(lb: float, ub: float, xlim: tuple[float, float]) -> tuple[float, float]:
        """Calculate xlim bounds when plotting the pattern"""
        if xlim is None:
            xlim = lb * 0.9, ub * 1.1

        if xlim == (-math.inf, math.inf):
            xlim = 0, 5
        elif xlim[0] == -math.inf:  # and xlim[1] < inf
            xlim = xlim[1] * 0.8, xlim[1]
        elif xlim[1] == math.inf:
            xlim = xlim[0], xlim[0] * 1.2
        return xlim

    ax = plt.gca() if ax is None else ax

    xlim = calc_xlim(lower_bound, upper_bound, xlim)

    lb = max(lower_bound, xlim[0])
    ub = min(upper_bound, xlim[1])
    rect = plt.Rectangle((lb, 0), ub - lb, 1, color=face_color)
    ax.add_patch(rect)
    if lower_bound > -math.inf:
        ax.axvline(
            lower_bound,
            linestyle=edge_linestyles[is_lower_bound_closed],
            linewidth=edge_linewidth,
            color='k'
        )
    if upper_bound < math.inf:
        ax.axvline(
            upper_bound,
            linestyle=edge_linestyles[is_upper_bound_closed],
            linewidth=edge_linewidth,
            color='k'
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for spine in ['left', 'right', 'top']:
        ax.spines[spine].set_visible(False)

    if text_loc == 'auto':
        left_width = lb - xlim[0]
        inner_width = ub - lb
        right_width = xlim[1] - ub
        max_width = max(left_width, inner_width, right_width)
        text_loc = 'right' if right_width == max_width else 'left' if left_width == max_width else 'center'

    if text_loc is not None:
        x, ha = {'right': (ub*1.01, 'left'), 'left': (lb*0.99, 'right'), 'center': ((lb+ub)/2, 'center')}[text_loc]
        ax.text(x, 0.5, pattern_text, ha=ha, va='center')

