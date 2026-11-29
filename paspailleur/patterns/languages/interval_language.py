import math
from collections.abc import Iterable, Generator
from numbers import Number
from typing import Optional, Literal

from matplotlib import pyplot as plt

from paspailleur.patterns.languages.decorators import pattern_property, pattern_method, NotBoundedError, require_bounds
from paspailleur.patterns.languages.pattern_language import PatternLanguage, Pattern
from paspailleur.patterns.pattern_errors import ImpossiblePatternError
from paspailleur.patterns.languages.plotters import plot_interval_bar
from paspailleur.patterns.languages.string_parsers import parse_interval_description


class IntervalLanguage(PatternLanguage):
    """
    Pattern Language adapted to Interval patterns and Numerical data where every "real-world" object is described by an interval of real numbers.
    For example, one can say that someone's age is in interval [18, 30], and that some price is in interval [3.14, 42).
    Intervals can have both open and closed bounds, depending on Language's parameters.
    In case of numerical data (e.g. given Age=20), the value _v_ is replaced by interval [v, v] (e.g. Age in [20,20])
    """
    TValue = tuple[tuple[float, bool], tuple[float, bool]]  # pair of (lower bound, upper bound), every bound is a pair (value, is_closed)
    TProtoValue = tuple[float, float]
    _controversy_placeholder = ((math.inf, True), (-math.inf, True))

    ######################################
    # Properties of the Pattern Language #
    ######################################
    def __init__(self, bound_universe: Iterable[float] = None, name: str = 'IntervalLanguage', allow_open_bounds: bool = True):
        super().__init__(name=name)
        self.bound_universe = bound_universe
        self.allow_open_bounds = allow_open_bounds

    @property
    def bound_universe(self) -> Optional[tuple[float, ...]]:
        return self._bound_universe

    @bound_universe.setter
    def bound_universe(self, value: Iterable[float]) -> None:
        self._bound_universe = None
        if value is None:
            return

        self._bound_universe = tuple(sorted(set(map(float, value))))

    @property
    def min_pattern(self) -> Pattern:
        """Return the least precise interval pattern possible, i.e. the interval [-inf, +inf]"""
        return self('[-inf, +inf]')

    @property
    def max_pattern(self) -> Pattern:
        """Return the most precise interval pattern possible, i.e. the empty interval ø"""
        return self(self._controversy_placeholder)

    ######################################
    # Operations with a Pattern Language #
    ######################################
    def fit(self, X: dict[str, TProtoValue]):
        """Extract bounds from the data"""
        self.bound_universe = None  # this influences self(x) function called later on
        bounds = []
        for x in X.values():
            pattern = self(x)
            bounds.extend([self.lower_bound(pattern), self.upper_bound(pattern)])
        self.bound_universe = bounds
        return self

    @require_bounds
    def atomic_patterns_generator(self, controlled: bool = False) -> Generator[tuple[Pattern, set[Pattern]], bool, None]:
        sorted_bounds = sorted(self.bound_universe)

        subatoms = set()
        for bound in sorted_bounds:
            atom = self.PatternClass(f'>= {bound}')
            to_continue = yield atom, subatoms
            subatoms = {atom}

            if controlled and to_continue is False: break

            if self.allow_open_bounds:
                atom = self.PatternClass(f'> {bound}')
                to_continue = yield atom, subatoms
                subatoms = {atom}
                if controlled and to_continue is False: break

        subatoms = set()
        for bound in sorted(self.bound_universe)[::-1]:
            atom = self.PatternClass(f'<= {bound}')
            to_continue = yield atom, subatoms
            subatoms = {atom}
            if controlled and to_continue is False: break

            if self.allow_open_bounds:
                atom = self.PatternClass(f'< {bound}')
                to_continue = yield atom, subatoms
                subatoms = {atom}
                if controlled and to_continue is False: break

    #########################
    # Creation of a Pattern #
    #########################
    def parse_string_description(self, description: str) -> TValue:
        """Transform a string into a value that one can use to make an ItemSet pattern"""
        return parse_interval_description(description, emptyset_placeholder=self._controversy_placeholder)

    def preprocess_value(self, value: TProtoValue) -> TValue:
        """Preprocess the value into a proper representation of an interval"""
        given_value = value  # save for possible future errors
        if given_value == self._controversy_placeholder:
            return self._controversy_placeholder  # a way to encode empty interval

        if isinstance(value, Number):
            value = (value, value)

        if len(value) == 2 and all(isinstance(v, Number) for v in value):
            value = (float(value[0]), True), (float(value[1]), True)

        lb, closed_lb = value[0]
        rb, closed_rb = value[1]

        if self._is_contradictory_value(value):
            return self._controversy_placeholder

        if self.bound_universe:
            if -math.inf < lb < self.bound_universe[0]:
                raise ImpossiblePatternError(
                    f'The lower bound of initialised value {given_value} is smaller than the smallest bound in '
                    f'{self} (i.e. {self.bound_universe[0]}).'
                )

            if self.bound_universe[-1] < rb < math.inf:
                raise ImpossiblePatternError(
                    f'The upper bound of initialised value {given_value} is greater than the largest bound in '
                    f'{self} (i.e. {self.bound_universe[1]}).'
                )

            lb_bounded = max(b for b in self.bound_universe if b <= lb) if lb > -math.inf else lb
            rb_bounded = min(b for b in self.bound_universe if rb <= b) if rb < math.inf else rb

            if lb_bounded < lb:
                closed_lb = False
                lb = lb_bounded
            if rb < rb_bounded:
                closed_rb = False
                rb = rb_bounded

        if not self.allow_open_bounds:
            closed_lb, closed_rb = True, True

        return (float(lb), bool(closed_lb)), (float(rb), bool(closed_rb))

    @staticmethod
    def _is_contradictory_value(value: TValue) -> bool:
        (lb, lb_closed), (ub, ub_closed) = value
        if lb > ub:
            return True
        if lb == ub:
            if not lb_closed or not ub_closed:
                return True
        return False


    ##################################
    # Operations on a single Pattern #
    ##################################
    @pattern_property
    def lower_bound(self, pattern: Pattern) -> float:
        """The lower bound of the interval"""
        return pattern.value[0][0]

    @pattern_property
    def is_lower_bound_closed(self, pattern: Pattern) -> bool:
        """Test if the lower bound of the interval is closed or open"""
        return pattern.value[0][1]

    @pattern_property
    def upper_bound(self, pattern: Pattern) -> float:
        """The upper bound of the interval"""
        return pattern.value[1][0]

    @pattern_property
    def is_upper_bound_closed(self, pattern: Pattern) -> bool:
        """Test if the upper bound of the interval is closed or open"""
        return pattern.value[1][1]

    @pattern_property
    def length(self, pattern: Pattern) -> int:
        """Number of non-infinite bounds in the interval"""
        return int(self.lower_bound(pattern) > -math.inf) + int(self.upper_bound(pattern) < math.inf)

    @pattern_method
    def atomise(self, pattern: Pattern, atoms_configuration: Literal['min', 'max'] = 'min') -> set[Pattern]:
        """Split the interval into the set of smaller one-sided intervals

        Parameters
        ----------
        pattern : Pattern
            The pattern to split.
        atoms_configuration: Literal['min', 'max']
            If 'min': return the minimal set of one-sided intervals: one for each non-infinite bound of the interval.
            If 'max': return all one-sided intervals that are possible within the language
            and that are smaller than the given interval. (This requires `bound_universe` to be known)

        Returns
        -------
        atomic_patterns: set[Pattern]
            The set of one-sided intervals that are less precise than the pattern
        """
        assert atoms_configuration in {'min', 'max'}
        (lb, lb_closed), (ub, ub_closed) = pattern.value

        if atoms_configuration == 'min':
            atoms = []
            if lb != -math.inf:
                atoms.append( ((lb, lb_closed), (math.inf, True)) )
            if ub != math.inf:
                atoms.append( ((-math.inf, True), (ub, ub_closed)) )
            return {self(atom) for atom in atoms}

        # Given that atoms_configuration == 'max
        if self.bound_universe is None: raise NotBoundedError(self, 'atomise')

        bound_types_to_generate = [False, True] if self.allow_open_bounds else [True]

        atoms = []
        for bound in self.bound_universe:
            for is_bound_closed in bound_types_to_generate:
                if ub <= bound:
                    atoms.append( ((-math.inf, True), (bound, is_bound_closed)) )
                if bound <= lb:
                    atoms.append( ((bound, is_bound_closed), (math.inf, True)) )
        atoms = set(atoms)

        # remove atoms that are not less precise than the given pattern
        if ub_closed:
            atoms -= {((-math.inf, True), (ub, False))}
        if lb_closed:
            atoms -= {((lb, False), (math.inf, True))}

        return {self(atom) for atom in atoms}


    ###################################
    # Operations on multiple Patterns #
    ###################################
    @pattern_method
    def meet(self, *patterns: Pattern) -> Pattern:
        """Find the maximal common subpattern of `patterns`, i.e. unite the intervals from `patterns`

        Notes
        -----
        Yes, maximal common sub-pattern for intervals is the union of patterns and not the intersection.
        The intuition is that the wider is the interval the less precise and the less restrictive it is.
        So, the least restrictive interval and the minimal interval pattern is the interval [-inf, +inf],
        and the most restrictive interval and the maximal interval pattern is the empty interval ø.
        The meet operation `meets` the restrictions of `patterns` so it brings us closer to the minimal interval [-inf, +inf].
        """
        (lb, lb_closed), (ub, ub_closed) = self.max_pattern.value
        for (val_lb, val_lb_closed), (val_ub, val_ub_closed) in self.values(*patterns):
            if val_lb < lb:
                lb = val_lb
                lb_closed = val_lb_closed
            elif val_lb == lb:
                lb_closed = lb_closed or val_lb_closed

            if val_ub > ub:
                ub = val_ub
                ub_closed = val_ub_closed
            elif val_ub == ub:
                ub_closed = ub_closed or val_ub_closed

        return self(((lb, lb_closed), (ub, ub_closed)))

    @pattern_method
    def join(self, *patterns: Pattern) -> Pattern:
        """Fina the minimal common super-pattern of `patterns`, i.e. intersect the intervals from `patterns`

        Notes
        -----
        Yes, minimal common super-pattern for intervals is the intersection of patterns and not the union.
        The intuition is that the narrower is the interval the more precise and the more restrictive it is.
        So, the least restrictive interval and the minimal interval pattern is the interval [-inf, +inf],
        and the most restrictive interval and the maximal interval pattern is the empty interval ø.
        The join operation `joins` the restrictions of `patterns` and brings us closer to the maximal pattern ø.
        """
        (lb, lb_closed), (ub, ub_closed) = self.min_pattern.value
        for (val_lb, val_lb_closed), (val_ub, val_ub_closed) in self.values(*patterns):
            if val_lb > lb:
                lb = val_lb
                lb_closed = val_lb_closed
            elif val_lb == lb:
                lb_closed = lb_closed and val_lb_closed

            if val_ub < ub:
                ub = val_ub
                ub_closed = val_ub_closed
            elif val_ub == ub:
                ub_closed = ub_closed and val_ub_closed

            if self._is_contradictory_value(((lb, lb_closed), (ub, ub_closed))):
                (lb, lb_closed), (ub, ub_closed) = self._controversy_placeholder
                break

        return self(((lb, lb_closed), (ub, ub_closed)))

    @pattern_method
    def issubpattern(self, pattern: Pattern, other: Pattern) -> bool:
        """Test is `pattern` is less precise (or equal) than `other`, i.e. if `pattern`s interval covers `other`s interval"""
        left_subpattern, right_subpattern = False, False

        (lb, lb_closed), (ub, ub_closed) = pattern.value
        (other_lb, other_lb_closed), (other_ub, other_ub_closed) = other.value
        if lb < other_lb:
            left_subpattern = True
        elif lb == other_lb:
            left_subpattern = lb_closed or (lb_closed == other_lb_closed)

        if ub > other_ub:
            right_subpattern = True
        elif ub == other_ub:
            right_subpattern = ub_closed or (ub_closed == other_ub_closed)

        return left_subpattern and right_subpattern

    @pattern_method
    def difference(self, pattern: Pattern, *others: Pattern) -> Pattern:
        """Remove the common bounds between `pattern` and `others`"""
        diff = pattern
        min_value = self.min_pattern.value

        for other in others:
            if self.isequal(diff, other):
                diff = self(min_value)
                break

            if self.issubpattern_proper(diff, other):
                continue

            if diff.value[0] == other.value[0]:
                diff = self( (min_value[0], diff.value[1]))
            if diff.value[1] == other.value[1]:
                diff = self( (diff.value[0], min_value[1]) )

        return diff

    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def _stringify_value(self, value: TValue) -> str:
        return str(self._format_value(value, ''))

    def _repr_value(self, value: TValue) -> str:
        return self._stringify_value(value)

    def _format_value(self, value: TValue, spec: str) -> str:
        if value == self._controversy_placeholder:
            return 'ø'

        (lb, lb_closed), (ub, ub_closed) = value
        if lb == ub:
            return f"{value[0][0]:{spec}}"

        if lb == -math.inf and lb_closed and ub < math.inf:
            return '<' + ('=' if ub_closed else '') + f' {ub:{spec}}'
        if ub == math.inf and ub_closed and lb > -math.inf:
            return '>' + ('=' if lb_closed else '') + f' {lb:{spec}}'

        lbound_sign = '[' if lb_closed else '('
        ubound_sign = ']' if ub_closed else ')'
        return f"{lbound_sign}{lb:{spec}}, {ub:{spec}}{ubound_sign}"

    @pattern_method
    def plot(
            self, pattern: Pattern,
            ax: plt.Axes = None, subpattern: Pattern = None, face_color='lightblue', xlim=None,
            text_loc: Literal['auto', 'left', 'right', 'center', None]='auto',
            edge_linewidth=2, edge_linestyles: tuple[str, str] = ('--', '-'),
            **kwargs
    ) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        if pattern is None: return

        if subpattern is not None and xlim is None:
            xlim = self.lower_bound(subpattern), self.upper_bound(subpattern)

        plot_interval_bar(
            lower_bound=self.lower_bound(pattern), is_lower_bound_closed=self.is_lower_bound_closed(pattern),
            upper_bound=self.upper_bound(pattern), is_upper_bound_closed=self.is_upper_bound_closed(pattern),
            pattern_text=f"{pattern}",
            ax=ax, face_color=face_color, xlim=xlim, text_loc=text_loc,
            edge_linewidth=edge_linewidth, edge_linestyles=edge_linestyles,
        )


class ClosedIntervalLanguage(IntervalLanguage):
    def __init__(self, bound_universe: Iterable[float] = None, name: str = 'ClosedIntervalLanguage'):
        super().__init__(bound_universe, name, allow_open_bounds=False)

    @property
    def allow_open_bounds(self) -> bool:
        return False

    @allow_open_bounds.setter
    def allow_open_bounds(self, value):
        if value is False:
            return

        raise ValueError('For ClosedIntervalLanguage, `allow_open_bounds` parameter is fixed to be False. '
                         'Refer to IntervalLanguage if you want to have both open and closed bounds.')
