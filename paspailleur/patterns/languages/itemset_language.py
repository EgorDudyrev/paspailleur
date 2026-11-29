from functools import reduce
from typing import Optional, Literal

from matplotlib import pyplot as plt

from paspailleur.patterns.pattern import Pattern
from paspailleur.patterns.languages.pattern_language import PatternLanguage
from paspailleur.patterns.pattern_errors import ImpossiblePatternError
from paspailleur.patterns.languages.decorators import pattern_method, pattern_property, require_bounds
from collections.abc import Iterable, Hashable, Generator

from paspailleur.patterns.languages.string_parsers import parse_string_of_constants
from . import plotters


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
    def __init__(self, *, item_universe: TProtoValue = None, name: str = 'ItemSetLanguage'):
        super().__init__(name=name)
        self.item_universe = item_universe

    @property
    def item_universe(self) -> TValue:
        return self._item_universe

    @item_universe.setter
    def item_universe(self, value: Optional[TProtoValue]):
        self._item_universe = None
        if value is None:
            return

        if isinstance(value, str):
            value = self.parse_string_description(value)
        self._item_universe = frozenset(self.preprocess_value(value))

    @property
    def min_pattern(self) -> Pattern:
        """Return the smallest possible ItemSet pattern, which is the emptyset"""
        return self(set())

    @property
    @require_bounds
    def max_pattern(self) -> Pattern:
        """Return the largest possible ItemSet pattern, which is the `item_universe`"""
        return self(self.item_universe)


    ######################################
    # Operations with a Pattern Language #
    ######################################
    def fit(self, X: dict[str, TProtoValue]):
        """Set Language parameters according to the data `X`"""
        self.item_universe = None  # this influences self(x) function called later on
        self.item_universe = reduce(frozenset.union, [self(x).value for x in X.values()], frozenset())
        return self

    @require_bounds
    def atomic_patterns_generator(self, controlled: bool = False) -> Generator[tuple[Pattern, set[Pattern]], bool, None]:
        for item in self.item_universe:
            yield self.PatternClass({item}), set()

    #########################
    # Creation of a Pattern #
    #########################
    def parse_string_description(self, description: str) -> TProtoValue:
        """Transform a string into a value that one can use to make an ItemSet pattern"""
        return frozenset(parse_string_of_constants(description))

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
    def length(self, pattern: Pattern) -> int:
        """Number of items in the itemset"""
        return len(pattern.value)

    @pattern_method
    def atomise(self, pattern: Pattern, atoms_configuration: Literal['min', 'max'] = 'min') -> set[Pattern]:
        """Split ItemSet pattern into a set of singleton item pattern.

        Parameters
        ----------
        pattern : Pattern
            The pattern to split.
        atoms_configuration: Literal['min', 'max']
            Does not affect the output when applied to ItemSetLanguage. Is required for the compatibility reasons.

        Returns
        -------
        atomic_patterns: set[Pattern]
            The set of patterns, each representing an item in the `pattern`.
        """
        return {self({v}) for v in pattern.value}


    ###################################
    # Operations on multiple Patterns #
    ###################################
    @pattern_method
    def meet(self, *patterns: Pattern) -> Pattern:
        """Find the maximal common sub-itemset of `patterns`, i.e. intersect the itemsets"""
        if len(patterns) == 0:
            return self.max_pattern
        return self(reduce(frozenset.intersection, self.values(*patterns)))

    @pattern_method
    def join(self, *patterns: Pattern) -> Pattern:
        """Find the minimal common super-itemset of `patterns`, i.e. the union of the itemsets"""
        if len(patterns) == 0:
            return self.min_pattern
        return self(reduce(frozenset.union, self.values(*patterns)))

    @pattern_method
    def issubpattern(self, pattern: Pattern, other: Pattern) -> bool:
        """Test if `pattern` is less precise (or equal) than `other`, i.e. if `pattern` contains all items of `other`"""
        return pattern.value <= other.value

    @pattern_method
    def issuperpattern(self, pattern: Pattern, other: Pattern) -> bool:
        """Test if `pattern` is more precise (or equal) than `other`, i.e. if all items of `pattern` lie in `other`"""
        return pattern.value >= other.value

    @pattern_method
    def issubpattern_proper(self, pattern: Pattern, other: Pattern) -> bool:
        """Test if `pattern` is strictly less precise than `other`, i.e. if `other` contains all items of `pattern` plus some more"""
        return pattern.value < other.value

    @pattern_method
    def issuperpattern_proper(self, pattern: Pattern, other: Pattern) -> bool:
        """Test if `pattern` is strictly more precise than `other`, i.e. if `pattern` contains all items of `other` plus some more"""
        return pattern.value > other.value

    @pattern_method
    def difference(self, pattern: Pattern, *others: Pattern) -> Pattern:
        subtracted_value = pattern.value - reduce(frozenset.union, self.values(*others), frozenset())
        return self(subtracted_value)


    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def _stringify_value(self, value: TValue) -> str:
        return str(set(value)) if len(value) != 1 else str(next(iter(value)))

    def _repr_value(self, value: TValue) -> str:
        return repr(set(value)) if len(value) != 1 else repr(next(iter(value)))

    def _format_value(self, value: TValue, spec: str) -> str:
        return f"{set(value):{spec}}" if len(value) != 1 else f"{next(iter(value)):{spec}}"

    @pattern_method
    def plot(
            self, pattern: Pattern,
            ax: plt.Axes = None, superpattern: Pattern = None, type_: Literal['grid', 'wordcloud'] = 'wordcloud',
            cmap=plt.colormaps.get_cmap('Accent'), vals_per_row: int = None,
            random_state=42, scale_font_with_length: bool = True,
            **kwargs
    ) -> None:
        """Visualise the pattern via Matplotlib.pyplot

        Depending on the specifics of the visualisation,
        the `pattern` can be contextualised by its `subpattern` and/or its `superpattern`.
        """
        if pattern is None: return

        ax = plt.gca() if ax is None else ax
        superpattern = self(superpattern) if superpattern is not None else pattern

        if type_ == 'grid':
            vals = sorted(superpattern.value)
            vals_per_row = len(vals) if vals_per_row is None else vals_per_row
            activated = [v in pattern.value for v in vals]
            plotters.plot_rectangles(
                ax, [self._stringify_value(v) for v in vals], vals_per_row,
                [cmap(i) if is_active else 'lightgray' for i, is_active in enumerate(activated)],
                [None if is_active else 'XXX' for is_active in activated],
                activated
            )
        if type_ == 'wordcloud':
            plotters.plot_wordcloud(
                ax,
                [self._stringify_value({v})[2:-2] for v in pattern.value],
                [self._stringify_value({v})[2:-2] for v in superpattern.value],
                #map(self._stringify_value, pattern.value), map(self._stringify_value, superpattern.value),
                random_state, scale_font_with_length)
