import math
from ast import literal_eval
from functools import reduce
from typing import Optional, Literal

from matplotlib import pyplot as plt

from .pattern_language import PatternLanguage, pattern_method, pattern_property, ImpossiblePatternError
from collections.abc import Iterable, Hashable, Collection


class ItemSetLanguage(PatternLanguage):
    """
    Pattern Language adapted to ItemSet patterns when every "real-world" object is described by a set of "items" or "tag" or "attributes".
    For example, an object is described by a set {"yellow", "big"} when it is _both_ "yellow" and "big".

    References
    ----------
    Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules in large databases.
    """
    TValue = frozenset[Hashable]
    TProtoValue = Iterable[Hashable]

    ######################################
    # Properties of the Pattern Language #
    ######################################
    def __init__(self, universe: TProtoValue = None, name: str = 'ItemSetLanguage'):
        super().__init__(name)
        self.item_universe: Optional = frozenset(universe) if universe is not None else None

    @property
    def PatternClass(self):  # redefine PatternClass property for the sake of TypeHints
        return super().PatternClass

    def __hash__(self):
        return hash((self.name, self.item_universe))

    @property
    def min_pattern(self) -> PatternClass:
        """Return the smallest possible ItemSet pattern, which is the emptyset"""
        return self(set())

    @property
    def max_pattern(self) -> Optional[PatternClass]:
        """Return the largest possible ItemSet pattern, which is the `item_universe`"""
        return self(self.item_universe)


    #########################
    # Creation of a Pattern #
    #########################
    def parse_string_description(self, description: str) -> TProtoValue:
        """Transform a string into a value that one can use to make an ItemSet pattern"""
        parsed_value = None

        try:
            parsed_value = literal_eval(description)
        except Exception as e:
            pass

        if parsed_value is not None and isinstance(parsed_value, Iterable):
            return frozenset(parsed_value)

        if is_bounded := description.startswith(('(', '[', '{')) and description.endswith((')', ']', '}')):
            description = description[1:-1]
        value_iterator = description.split(',')
        parsed_value = []
        for v in value_iterator:
            try:
                new_v = literal_eval(v)
            except:
                new_v = v
            parsed_value.append(new_v)

        if parsed_value is not None:
            return frozenset(parsed_value)

        raise ValueError(f'Could not parse {description} as an ItemSet value')

    def preprocess_value(self, value: TProtoValue) -> TValue:
        """Preprocess the value into a proper frozenset of items"""
        value = frozenset(value)
        if self.item_universe is not None:
            if not (value <= self.item_universe):
                raise ImpossiblePatternError(
                    f"Passed value contains items {set(value - self.item_universe)} not found in {self.item_universe=}")

        return value

    ##################################
    # Operations on a single Pattern #
    ##################################
    @pattern_property
    def length(self, pattern: PatternClass) -> int:
        """Number of items in the itemset"""
        return len(pattern.value)

    @pattern_method
    def atomise(self, pattern: PatternClass, atoms_configuration: Literal['min', 'max'] = 'min') -> set[PatternClass]:
        """Split ItemSet pattern into a set of singleton item pattern.

        Parameters
        ----------
        pattern : PatternClass
            The pattern to split.
        atoms_configuration: Literal['min', 'max']
            Does not affect the output when applied to ItemSetLanguage. Is required for the compatibility reasons.

        Returns
        -------
        atomic_patterns: set[PatternClass]
 å           The set of patterns, each representing an item in the `pattern`.
        """
        return {self({v}) for v in pattern.value}


    ###################################
    # Operations on multiple Patterns #
    ###################################
    @pattern_method
    def meet(self, *patterns: PatternClass) -> PatternClass:
        """Find the maximal common sub-itemset of `patterns`, i.e. intersect the itemsets"""
        if len(patterns) == 0:
            return self.max_pattern
        return self(reduce(frozenset.intersection, self.values(*patterns)))

    @pattern_method
    def join(self, *patterns: PatternClass) -> PatternClass:
        """Find the minimal common super-itemset of `patterns`, i.e. the union of the itemsets"""
        if len(patterns) == 0:
            return self.min_pattern
        return self(reduce(frozenset.union, self.values(*patterns)))

    @pattern_method
    def issubpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is less precise (or equal) than `other`, i.e. if `pattern` contains all items of `other`"""
        return pattern.value <= other.value

    @pattern_method
    def issuperpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is more precise (or equal) than `other`, i.e. if all items of `pattern` lie in `other`"""
        return pattern.value >= other.value

    @pattern_method
    def issubpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is strictly less precise than `other`, i.e. if `other` contains all items of `pattern` plus some more"""
        return pattern.value < other.value

    @pattern_method
    def issuperpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is strictly more precise than `other`, i.e. if `pattern` contains all items of `other` plus some more"""
        return pattern.value > other.value

    @pattern_method
    def subtract(self, base: PatternClass, *subtrahends: PatternClass) -> PatternClass:
        subtracted_value = base.value - reduce(frozenset.union, self.values(*subtrahends), frozenset())
        return self(subtracted_value)


    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def _stringify_value(self, value: TValue) -> str:
        return str(set(value))

    def _repr_value(self, value: TValue) -> str:
        return repr(set(value))

    def _format_value(self, value: TValue, spec: str) -> str:
        return f"{set(value):{spec}}"

    @pattern_method
    def plot(
            self, pattern: PatternClass,
            ax: plt.Axes = None, superpattern: PatternClass = None, type_: Literal['grid', 'wordcloud'] = 'wordcloud',
            cmap=plt.cm.get_cmap('Accent'), vals_per_row: int = None,
            random_state=42, scale_font_with_length: bool = True,
            **kwargs
    ) -> None:
        """Visualise the pattern via Matplotlib.pyplot

        Depending on the specifics of the visualisation,
        the `pattern` can be contextualised by its `subpattern` and/or its `superpattern`.
        """
        ax = plt.gca() if ax is None else ax
        superpattern = self(superpattern) if superpattern is not None else pattern

        if type_ == 'grid':
            vals = sorted(superpattern.value)
            vals_per_row = len(vals) if vals_per_row is None else vals_per_row
            activated = [v in pattern.value for v in vals]
            self._plot_rectangles(
                ax, [self._stringify_value(v) for v in vals], vals_per_row,
                [cmap(i) if is_active else 'lightgray' for i, is_active in enumerate(activated)],
                [None if is_active else 'XXX' for is_active in activated],
                activated
            )
        if type_ == 'wordcloud':
            self._plot_wordcloud(
                ax,
                [self._stringify_value({v})[2:-2] for v in pattern.value],
                [self._stringify_value({v})[2:-2] for v in superpattern.value],
                #map(self._stringify_value, pattern.value), map(self._stringify_value, superpattern.value),
                random_state, scale_font_with_length)

    @staticmethod
    def _plot_rectangles(
            ax: plt.Axes, values: Collection[str], n_vals_per_row: int,
            colors: list, hatches: list, fills: list[bool],
    ):
        ax.set_xlim((0, n_vals_per_row))
        ax.set_ylim((0, math.ceil(len(values) / n_vals_per_row)))
        ax.set_xticks([]); ax.set_yticks([])
        ax.axis('off')

        for i, v in enumerate(values):
            x, y = i % n_vals_per_row, i // n_vals_per_row
            rect = plt.Rectangle((x, y), 1, 1, color=colors[i],
                                 hatch=hatches[i], fill=fills[i])
            ax.add_patch(rect)
            ax.text(x + 0.5, y + 0.5, v, ha='center', va='center')

    @staticmethod
    def _plot_wordcloud(
            ax: plt.Axes,
            pattern_value: Iterable[str],
            superpattern_value: Iterable[str],
            random_state: int, scale_font_with_length: bool
    ) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        from wordcloud import WordCloud
        wc = WordCloud(background_color="white", repeat=False, random_state=random_state)
        freqs = {
            item: 1 / len(item)
            if scale_font_with_length else 1
            for item in superpattern_value
        }
        wc.generate_from_frequencies(freqs)
        activated = {f"{item}" for item in pattern_value}
        wc.layout_ = [entry[:-1]+(entry[-1] if entry[0][0] in activated else 'lightgray',) for entry in wc.layout_]

        ax.axis('off')
        ax.imshow(wc, interpolation="bilinear")
