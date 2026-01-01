import ast
from typing import TypeVar, Hashable, Literal, Optional, Self

from matplotlib import pyplot as plt


TValue = TypeVar("TValue")  # type of pattern.value


class Pattern(Hashable):
    """
    An object of Pattern class represents a constant
    whose value is defined by `value` and whose type is defined by a PatternLanguage.
    """
    def __init__(self, value: TValue, language_reference: "PatternLanguage", language_hash: int = None) -> None:
        self._value = value
        self._language = language_reference
        self._language_hash = hash(language_hash) if language_hash is None else language_hash

    @property
    def value(self) -> TValue:
        """Value of the pattern. Fully defines the 'meaning' of the pattern"""
        return self._value

    @property
    def language(self) -> "PatternLanguage":
        return self._language

    def __and__(self, other: Self) -> Self:
        """A shorthand for self.meet(other)... which is a shorthand for self.language.meet(self, other)"""
        return self.language.meet(self, other)

    def __or__(self, other: Self) -> Self:
        """A shorthand for self.join(other) which is a shorthand for self.language.join(self, other)"""
        return self.language.join(self, other)

    def __sub__(self, other):
        """A shorthand for self.subtract(other) which is a shorthand for self.language.subtract(self, other)"""
        return self.language.subtract(self, other)

    def __len__(self) -> int:
        """A shorthand for self.language.length(self)"""
        return self.language.length(self)

    def __eq__(self, other: Self) -> bool:
        """A shorthand for self.language.isequal(self, other)"""
        return self.language.isequal(self, other)

    def __le__(self, other: Self) -> bool:
        """A shorthand for self.language.issubpattern(self, other)"""
        return self.language.issubpattern(self, other)

    def __lt__(self, other: Self) -> bool:
        """A shorthand for self.language.issubpattern_proper(self, other)"""
        return self.language.issubpattern_proper(self, other)

    def __hash__(self) -> int:
        """A shorthand for self.language.hash_pattern(self)"""
        return self.language.hash_pattern(self)


class PatternLanguage:
    """
    Pattern Language class covers all the operations w.r.t. a specific pattern type.
    If a "pattern" is a variable, then "PatternLanguage" is its class/its type.
    """
    TPattern = TypeVar("TPattern", bound=Pattern)  # type of pattern
    TProtoValue = TypeVar("TProtoValue")  # value from which a pattern can be constructed

    ###################################
    # Operations on multiple Patterns #
    ###################################
    def meet(self, *patterns: TPattern) -> TPattern:
        """Find the maximal common subpattern of `patterns`

        The resulting "meet" pattern is smaller (i.e. less precise) than all the input patterns,
        but is greater than all the other patterns that are smaller than all the input patterns
        (so it is the greatest lower bound of `patterns`, aka the infimum of `patterns`).
        """
        raise NotImplementedError

    def join(self, *patterns: TPattern) -> TPattern:
        """Find the minimal common superpattern of `patterns`

        The resulting "join" pattern is greater (i.e. more precise) than all the input patterns,
        but is smaller than all the other patterns that are greater than all the input patterns
        (so it is the least upper bound of `patterns`, aka the supremum of `patterns`).
        """
        raise NotImplementedError

    def subtract(self, base: TPattern, *subtrahends: TPattern) -> TPattern:
        """Minimise `base` pattern by removing `subtrahends` from it (if possible)

        The function might be useful when visualising and printing the patterns.
        For example, when printing implication `p`=>`q` where both `p` and `q` are patterns from the same language,
        one can print `p` => `q-p` as it would be easier to read.
        (Here `q-p` is a shorthand for `PLanguage.subtract(q, p)`).
        """
        raise NotImplementedError

    def issubpattern(self, pattern: TPattern, other: TPattern) -> bool:
        """Test if `pattern` is smaller (i.e. less precise, less restrictive) than or equal to the `other` one.

        The operation is reflexive, that is `issubpattern(pattern, pattern)` should always give `True`.
        """
        raise NotImplementedError

    def issubpattern_proper(self, pattern: TPattern, other: TPattern) -> bool:
        """Test if `pattern` is smaller (i.e. less precise, less restrictive) than the `other` one.

        The operation is irreflexive, that is `issubpattern_proper(pattern, pattern)` should always give `False`.
        """
        raise NotImplementedError

    def issuperpattern(self, pattern: TPattern, other: TPattern) -> bool:
        """Test if `pattern` is greater (i.e. more precise, more restrictive) than or equal to the `other` one.

        The operation is reflexive, that is `issuperpattern(pattern, other)` should always give `True`.
        """
        raise NotImplementedError

    def issuperpattern_proper(self, pattern: TPattern, other: TPattern) -> bool:
        """Test if `pattern` is greater (i.e. more precise, more restrictive) than to the `other` one.

        The operation is irreflexive, that is `issuperpattern_proper(pattern, other)` should always give `False`.
        """
        raise NotImplementedError

    def isequal(self, pattern: TPattern, other: TPattern) -> bool:
        """Test if `pattern` is equal to the `other` one"""
        return pattern.value == other.value

    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def format(self, pattern: TPattern, spec: str) -> str:
        """Turn the pattern into a string in an f-string-like manner"""
        return f"{pattern.value:{spec}}"

    def plot(self, pattern: TPattern, ax: plt.Axes = None, subpattern: TPattern = None, superpattern: TPattern = None, **kwargs) -> None:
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

    ##################################
    # Operations on a single Pattern #
    ##################################
    def length(self, pattern: TPattern) -> int:
        """Compute the length of `pattern` i.e. the minimal number of atomic patterns required to generate this pattern"""
        raise NotImplementedError


    def atomise(self, pattern: TPattern, atoms_configuration: Literal['min', 'max']) -> set[TPattern]:
        """Split the `pattern` into atomic patterns, i.e. the set of unsplittable patterns whose join is the `pattern`.

        Parameters
        ----------
        pattern : TPattern
            The pattern to split.
        atoms_configuration: Literal['min', 'max']
            If 'max' then returns _all_ atomic (so "unsplittable") patterns whose join equals to the original pattern.
            If 'min' the returns the _minimal_ set of atomic patterns whose join equals to the current pattern.

        Returns
        -------
        atomic_patterns: set[Self]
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

    def atomic_patterns(self, pattern: TPattern) -> set[TPattern]:
        """Return the set of all less precise patterns that cannot be obtained by join of other patterns.

        Returns
        -------
        atoms: set[Self]
            A set of atomic patterns.

        Raises
        ------
        NotImplementedError
            This method should be implemented in subclasses.
        """
        return self.atomise(pattern, atoms_configuration='max')

    def hash_pattern(self, pattern: TPattern) -> int:
        """Compute the hash value of the `pattern`"""
        return hash(pattern.value)

    ######################################
    # Properties of the Pattern Language #
    ######################################
    @property
    def min_pattern(self) -> Optional[TPattern]:
        """Return the smallest pattern possible within the Pattern Language.

        If the minimal pattern cannot be identified, return None.
        """
        raise NotImplementedError

    @property
    def max_pattern(self) -> Optional[TPattern]:
        """Return the greatest pattern possible within the Pattern Language.

        If the maximal pattern cannot be identified, return None.
        """
        raise NotImplementedError
