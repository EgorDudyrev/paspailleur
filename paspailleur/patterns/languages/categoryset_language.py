from collections.abc import Hashable, Iterable
from functools import reduce
from typing import Optional, Literal

from matplotlib import pyplot as plt

from paspailleur.patterns.languages.string_parsers import parse_string_of_constants
from paspailleur.patterns.languages.pattern_language import PatternLanguage, ImpossiblePatternError, pattern_property, \
    pattern_method
from paspailleur.patterns.pattern import Pattern
from . import plotters


class CategorySetLanguage(PatternLanguage):
    """
    Pattern Language adapted to CategorySet patterns and Categorical data
    where every "real-world" object by a set of incomparable "categories".
    For example, an object is described by a CategorySet {"red", "blue"} when it is either "red" _or_ "blue".
    """
    TValue = frozenset[Hashable]
    TProtoValue = Iterable[Hashable]

    ######################################
    # Properties of the Pattern Language #
    ######################################
    def __init__(self, *, category_universe: TProtoValue = None, name: str = 'CategorySetLanguage'):
        super().__init__(name=name)
        self.category_universe: Optional = frozenset(category_universe) if category_universe is not None else None

    @property
    def PatternClass(self) -> type[Pattern]:  # redefine PatternClass property for the sake of TypeHints
        return super().PatternClass


    @property
    def min_pattern(self) -> Optional[PatternClass]:
        """Return the least precise CategorySet pattern that covers all the `category_universe`"""
        return self(self.category_universe) if self.category_universe else None
    
    @property
    def max_pattern(self) -> PatternClass:
        """Return the most precise CategorySet pattern that covers no categories at all"""
        return self(set())


    ######################################
    # Operations with a Pattern Language #
    ######################################
    def fit(self, X: dict[str, TProtoValue]):
        """Set Language parameters according to the data `X`"""
        self.category_universe = reduce(frozenset.union, [self(x).value for x in X.values()], set())


    #########################
    # Creation of a Pattern #
    #########################
    def parse_string_description(self, description: str) -> TProtoValue:
        """Transform a string into a ProtoValue for a CategorySet pattern"""
        return frozenset(parse_string_of_constants(description))

    def preprocess_value(self, value: TProtoValue) -> TValue:
        """Turn ProtoValue into a legitimate value for a CategorySet pattern"""
        value = frozenset(value)
        if self.category_universe is not None:
            if not (value <= self.category_universe):
                raise ImpossiblePatternError(
                    f"Passed value contains categories {set(value - self.category_universe)} not found in {self.category_universe=}"
                )
        return value

    ##################################
    # Operations on a single Pattern #
    ##################################
    @pattern_property
    def length(self, pattern: PatternClass) -> Optional[int]:
        """How many categories to remove from category_universe to get to this pattern"""
        if self.category_universe is None:
            return None
        return len(self.category_universe) - len(pattern.value)

    @pattern_method
    def atomise(self, pattern: PatternClass, atoms_configuration: Literal['min', 'max'] = 'min') -> Optional[set[PatternClass]]:
        """Split CategorySet pattern into its subpatterns that contain all-but-one categories from category_universe

        A way to think about this is that, if `pattern` "negates" _n_ categories (so, _n_ = len(pattern.value)-len(category_universe)),
        then all atomic patterns negate just one category from category_universe while covering all categories from `pattern`.
        """
        if self.category_universe is None:
            return None
        return {self(self.category_universe - {v}) for v in self.category_universe - pattern.value}

    ###################################
    # Operations on multiple Patterns #
    ###################################
    @pattern_method
    def meet(self, *patterns: PatternClass) -> PatternClass:
        """Find the maximal common sub-CategorySet of `patterns`, i.e. the union of CategorySets from each pattern"""
        if len(patterns) == 0:
            return self.max_pattern
        return self(reduce(frozenset.union, self.values(*patterns)))

    @pattern_method
    def join(self, *patterns: PatternClass) -> Optional[PatternClass]:
        """Find the minimal common super-CategorySet of `patterns`, i.e. the intersection of CategorySets from each pattern"""
        if len(patterns) == 0:
            return self.min_pattern
        return self(reduce(frozenset.intersection, self.values(*patterns)))

    @pattern_method
    def issubpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is less precise (or equal) than `other`, i.e. if `pattern` covers all categories of `other`"""
        return pattern.value >= other.value

    @pattern_method
    def issuperpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is more precise (or equal) than `other`, i.e. if `pattern` covers only a part of categories of `other`"""
        return pattern.value <= other.value

    @pattern_method
    def issubpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is strictly less precise than `other`, i.e. if `pattern` covers all categories of `other` and some more"""
        return pattern.value > other.value

    @pattern_method
    def issuperpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is strictly more precise than `other`, i.e. if `pattern` contains all items of `other` plus some more"""
        return pattern.value < other.value

    @pattern_method
    def subtract(self, base: PatternClass, *subtrahends: PatternClass) -> PatternClass:
        if self.category_universe is None:
            return base
        subtrahend_atoms = reduce(frozenset.union, (p.atomise('max') for p in subtrahends))
        diff = base.atomise('max') - subtrahend_atoms
        return self.join(*diff)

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
            ax: plt.Axes = None, subpattern: PatternClass = None, type_: Literal['grid', 'wordcloud'] = 'wordcloud',
            cmap=plt.cm.get_cmap('Accent'), vals_per_row: int = None,
            random_state: int = 42, scale_font_with_length: bool = True,
            **kwargs
    ) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        ax = plt.gca() if ax is None else ax
        subpattern = self(subpattern) if subpattern is not None else self

        if type_ == 'grid':
            vals_per_row = len(subpattern.value) if vals_per_row is None else vals_per_row
            vals = sorted(subpattern.value)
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
                [self._stringify_value({v})[2:-2] for v in subpattern.value],
                random_state, scale_font_with_length
            )
