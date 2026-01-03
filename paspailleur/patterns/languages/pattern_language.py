import ast
import functools
from collections.abc import Iterator
from typing import TypeVar, Literal, Optional, Callable

from frozendict import frozendict
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin

from paspailleur.patterns.pattern import Pattern, TValue


class ImpossiblePatternError(ValueError):
    pass


def pattern_method(func: Callable) -> Callable:
    func._is_pattern_method = True
    return func


def pattern_property(func: Callable) -> Callable:
    func._is_pattern_property = True
    return func


class NotBoundedError(ValueError):
    def __init__(self, language: "PatternLanguage", method_name: "str") -> None:
        msg = (f"Method `{method_name}` requires {language} to be bounded. "
               f"You can either bound the language to some data using `fit` function "
               f"or define all language parameters (shown in `get_parameters()`) by hand.")
        super().__init__(msg)

def require_bounds(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(language_self: "PatternLanguage", *args, **kwargs) -> Callable:
        if not language_self.bounded:
            raise NotBoundedError(language_self, func.__name__)
        return func(language_self, *args, **kwargs)
    wrapper._requires_bounds = True
    return wrapper

def identity_when_unbounded(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(language_self: "PatternLanguage", pattern: Pattern, *args, **kwargs) -> Pattern:
        if not language_self.bounded:
            return pattern
        return func(language_self, pattern, *args, **kwargs)
    wrapper._identity_when_unbounded = True
    return wrapper


class PatternLanguage(TransformerMixin, BaseEstimator):
    """
    Pattern Language class covers all the operations w.r.t. a specific pattern type.
    If a "pattern" is a variable, then "PatternLanguage" is its class/its type.
    """
    TProtoValue = TypeVar("TProtoValue")  # value from which a pattern can be constructed

    ######################################
    # Properties of the Pattern Language #
    ######################################
    def __init__(self, *, name: str = "PatternLanguage"):
        self._pattern_class = None
        self.name = name

    @property
    def bounded(self) -> bool:
        return all(v is not None for v in self.get_params().values())

    @property
    def PatternClass(self) -> type[Pattern]:
        if self._pattern_class is None or self._pattern_class._language_hash != hash(self):
            self._build_pattern_class()
        return self._pattern_class

    def __hash__(self) -> int:
        """Hash value of the Pattern Language defined by its parameters"""
        return hash(frozendict(self.get_params()))

    @property
    def min_pattern(self) -> Optional[PatternClass]:
        """Return the smallest pattern possible within the Pattern Language.

        If the minimal pattern cannot be identified, return None.
        """
        raise NotImplementedError

    @property
    def max_pattern(self) -> Optional[PatternClass]:
        """Return the greatest pattern possible within the Pattern Language.

        If the maximal pattern cannot be identified, return None.
        """
        raise NotImplementedError

    @property
    def pattern_methods(self) -> dict[str, Callable]:
        """Dictionary of PatternLanguage methods that were registered as 'pattern method'

        Pattern methods can be registered by decorating them with @pattern_method_decorator.
        Pattern methods are then dynamically added to the PatternClass,
        so that they can be called directly from a PatternClass object,
        without explicitly referring to the original PatternLanguage.

        For example, `isequal(pattern_a, pattern_b)` is registered as a pattern method,
        so it is automatically added to the PatternClass under the same name:
        `pattern_a.isequal(pattern_b) == isequal(pattern_a, pattern_b)`.

        Important: The first argument of every pattern method should be of type PatternClass.
        """
        methods = {}
        for methodname in dir(self.__class__):
            method = getattr(self.__class__, methodname)
            if hasattr(method, "_is_pattern_method") and self._is_implemented(method):
                methods[methodname] = method

        return methods

    @property
    def pattern_properties(self) -> dict[str, Callable]:
        """Dictionary of PatternLanguage methods that were registered as 'pattern property'

        Pattern properties can be registered by decorating the corresponding methods with @pattern_property.
        Such methods will then appear in PatternClass as properties.

        For example, method `length(pattern)` is registered as a pattern property,
        so it is automatically added to the PatternClass as a property: `PatternClass.length`.

        Important: Methods registered as pattern properties should take just one argument which should be of type PatternClass.
        """
        properties = {}
        for methodname in dir(self.__class__):
            method = getattr(self.__class__, methodname)
            if hasattr(method, "_is_pattern_property") and self._is_implemented(method):
                properties[methodname] = method

        return properties

    @staticmethod
    def _is_implemented(func: Callable) -> bool:
        try:
            func(*([None] * func.__code__.co_argcount))
        except NotImplementedError:
            return False
        except:
            return True

        return True

    ######################################
    # Operations with a Pattern Language #
    ######################################
    def fit(self, X: dict[str, TProtoValue]):
        """Set Language parameters according to the data `X`"""
        raise NotImplementedError

    def transform(self, X: dict[str, TProtoValue]) -> dict[str, Pattern]:
        """Transform the input data into Patterns. Serves for scikit-learn Transformer compatibility"""
        return {k: self(v) for k, v in X.items()}

    def __sklearn_is_fitted__(self) -> bool:
        """Alias of `bounded` property for the sake of scikit-learn BaseEstimator compatibility"""
        return self.bounded

    ###################################
    # Operations on multiple Patterns #
    ###################################
    def values(self, *patterns: PatternClass) -> Iterator[TValue]:
        """Extract values from the given patterns"""
        return (p.value for p in patterns)

    @pattern_method
    def meet(self, *patterns: PatternClass) -> PatternClass:
        """Find the maximal common subpattern of `patterns`

        The resulting "meet" pattern is smaller (i.e. less precise) than all the input patterns,
        but is greater than all the other patterns that are smaller than all the input patterns
        (so it is the greatest lower bound of `patterns`, aka the infimum of `patterns`).
        """
        raise NotImplementedError

    @pattern_method
    def join(self, *patterns: PatternClass) -> PatternClass:
        """Find the minimal common superpattern of `patterns`

        The resulting "join" pattern is greater (i.e. more precise) than all the input patterns,
        but is smaller than all the other patterns that are greater than all the input patterns
        (so it is the least upper bound of `patterns`, aka the supremum of `patterns`).
        """
        raise NotImplementedError

    @pattern_method
    def difference(self, pattern: PatternClass, *others: PatternClass) -> PatternClass:
        """Minimise `pattern` pattern by removing `others` from it (if possible)

        The function might be useful when visualising and printing the patterns.
        For example, when printing implication `p`=>`q` where both `p` and `q` are patterns from the same language,
        one can print `p` => `q-p` as it would be easier to read.
        (Here `q-p` is a shorthand for `PLanguage.subtract(q, p)`).
        """
        raise NotImplementedError

    @pattern_method
    def issubpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is smaller (i.e. less precise, less restrictive) than or equal to the `other` one.

        The operation is reflexive, that is `issubpattern(pattern, pattern)` should always give `True`.
        """
        raise NotImplementedError

    @pattern_method
    def issubpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is smaller (i.e. less precise, less restrictive) than the `other` one.

        The operation is irreflexive, that is `issubpattern_proper(pattern, pattern)` should always give `False`.
        """
        return self.issubpattern(pattern, other) and not self.isequal(pattern, other)

    @pattern_method
    def issuperpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is greater (i.e. more precise, more restrictive) than or equal to the `other` one.

        The operation is reflexive, that is `issuperpattern(pattern, other)` should always give `True`.
        """
        return self.issubpattern(other, pattern)

    @pattern_method
    def issuperpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is greater (i.e. more precise, more restrictive) than to the `other` one.

        The operation is irreflexive, that is `issuperpattern_proper(pattern, other)` should always give `False`.
        """
        return self.issuperpattern(other, pattern) and not self.isequal(other, pattern)

    @pattern_method
    def isequal(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is equal to the `other` one"""
        return pattern.value == other.value

    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def stringify_pattern(self, pattern: PatternClass) -> str:
        """Return a short string representation of the `pattern`"""
        return self._stringify_value(pattern.value)

    def _stringify_value(self, value: TValue) -> str:
        """Return a string representation of the `value`"""
        return str(value)

    def repr_pattern(self, pattern: PatternClass) -> str:
        """Return a detailed string representation of the `pattern`"""
        return f"{repr(self)}({self._repr_value(pattern.value)})"

    def _repr_value(self, value: TValue) -> str:
        return repr(value)

    def format_pattern(self, pattern: PatternClass, spec: str) -> str:
        """Turn the pattern into a string in an f-string-like manner"""
        return self._format_value(pattern.value, spec)

    def _format_value(self, value: TValue, spec: str) -> str:
        return f"{value:{spec}}"

    @pattern_method
    def plot(self, pattern: PatternClass, ax: plt.Axes = None, subpattern: PatternClass = None, superpattern: PatternClass = None, **kwargs) -> None:
        """Visualise the pattern via Matplotlib.pyplot

        Depending on the specifics of the visualisation,
        the `pattern` can be contextualised by its `subpattern` and/or its `superpattern`.
        """
        raise NotImplementedError

    #########################
    # Creation of a Pattern #
    #########################
    def parse_string_description(self, description: str) -> TProtoValue:
        """Transform a string into a value that one can use to make a pattern"""
        return ast.literal_eval(description)

    def preprocess_value(self, value: TProtoValue) -> TValue:
        """Transform a proto-value into a valid value of some pattern"""
        return value

    def _build_pattern_class(self):
        """Dynamically construct a Python class for a pattern of the Pattern Language"""
        pattern_class = type("PatternClass", (Pattern,), {})
        pattern_class._language_reference = self
        pattern_class._language_hash = hash(self)

        def to_pattern_func(language_func):
            def pattern_func(pattern, *args, **kwargs):
                return language_func(self, pattern, *args, **kwargs)
            return pattern_func

        def test_implemented(func: Callable) -> bool:
            try:
                func(*([None]*func.__code__.co_argcount))
            except NotImplementedError:
                return False
            except:
                return True

            return True

        for methodname, method in self.pattern_methods.items():
            if test_implemented(method):
                setattr(pattern_class, methodname, to_pattern_func(method))

        for propname, prop in self.pattern_properties.items():
            if test_implemented(prop):
                setattr(pattern_class, propname, property(to_pattern_func(prop)))

        self._pattern_class = pattern_class

    def create_pattern(self, value: TProtoValue | str) -> PatternClass:
        """Create a new Pattern object based on the given `value`"""
        if isinstance(value, Pattern):
            value = value.value
        if isinstance(value, str):
            value = self.parse_string_description(value)
        value = self.preprocess_value(value)
        return self.PatternClass(value)

    def __call__(self, value: TProtoValue | str) -> PatternClass:
        """A shorthand for PatternLanguage.create_pattern(value)"""
        return self.create_pattern(value)

    ##################################
    # Operations on a single Pattern #
    ##################################
    @pattern_property
    def length(self, pattern: PatternClass) -> int:
        """Compute the length of `pattern` i.e. the minimal number of atomic patterns required to generate this pattern"""
        return len(self.atomise(pattern, atoms_configuration='min'))

    @pattern_method
    def atomise(self, pattern: PatternClass, atoms_configuration: Literal['min', 'max'] = 'min') -> set[PatternClass]:
        """Split the `pattern` into atomic patterns, i.e. the set of unsplittable patterns whose join is the `pattern`.

        Parameters
        ----------
        pattern : PatternClass
            The pattern to split.
        atoms_configuration: Literal['min', 'max']
            If 'max' then returns _all_ atomic (so "unsplittable") patterns whose join equals to the original pattern.
            If 'min' the returns the _minimal_ set of atomic patterns whose join equals to the current pattern.

        Returns
        -------
        atomic_patterns: set[PatternClass]
            The set of atomic patterns, i.e. the set of unsplittable patterns whose join equals to the pattern.


        Notes
        -----
        Speaking in terms of Ordered Set Theory:
        We say that every pattern can be represented as the join of a subset of atomic patterns,
        that are join-irreducible elements of the lattice of all patterns.

        Considering the set of atomic patterns as a partially ordered set (where the order follows the order on patterns),
        every pattern can be represented by an _antichain_ of atomic patterns (when `atoms_configuration` = 'min'),
        and by an _order ideal_ of atomic patterns (when `atoms_configuration` = 'max').

        """
        raise NotImplementedError

    @pattern_property
    def atomic_patterns(self, pattern: PatternClass) -> set[PatternClass]:
        """Return the set of all less precise patterns that cannot be obtained by join of other patterns.

        Returns
        -------
        atomic_patterns: set[PatternClass]
            A set of atomic patterns.

        Raises
        ------
        NotImplementedError
            This method should be implemented in subclasses.
        """
        return self.atomise(pattern, atoms_configuration='max')

    def hash_pattern(self, pattern: PatternClass) -> int:
        """Compute the hash value of the `pattern`"""
        return hash(pattern.value)
