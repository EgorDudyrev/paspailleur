from typing import TypeVar
from collections.abc import Hashable

from paspailleur.patterns.pattern_errors import ObsoletePatternError, ImpossiblePatternError

TValue = TypeVar("TValue")  # type of pattern.value


class ObsoletePatternError(Exception):
    def __init__(self, pattern_description: str):
        message = (f"Pattern {pattern_description} is obsolete:" +
                    "the parameters of pattern's language were updated and no longer support the given pattern."
                   "Please re-initialise the pattern using the updated pattern language")
        super().__init__(message)


class Pattern(Hashable):
    """
    Each Pattern is a frozen variable that one can use describe "real-world" objects.
    The pattern is fully described by its `value` property, and all operations on the pattern are defined by its `Language`.

    Attributes
    ----------
    value: TValue
        Pattern's value.
        Whatever (hashable) value that contains _all_ the information about the pattern
        and that can be used to re-create the pattern.
    Language: PatternLanguage
        A reference to the PatternLanguage that created the said pattern.

    All other pattern properties come as a shorthand for the respective methods of the Language.
    For example, `pattern.length` is a shorthand for `pattern.Language.length(pattern)`.

    Methods
    -------
    test_uptodate(raise_exception: bool):
        Test if the pattern still belongs to the Language who created it.
        That is, if the Language of the pattern can still create this pattern
        (or if some parameters of the Language have been updated and the pattern is no longer supported).

    All other methods come as a shorthand for the respective methods of the Language.
    For example, `pattern.isequal(other)` is a shorthand for `pattern.Language.isequal(other)`.
    """
    __slots__ = "_value", '_language_reference', '_language_hash'
    _language_reference: "PatternLanguage"
    _language_hash: int

    def __init__(self, value: TValue, trust_input: bool = False) -> None:
        value = value if trust_input else self.Language(value).value
        self._value = value

    @property
    def value(self) -> TValue:
        """Value of the pattern. Fully defines the 'meaning' of the pattern"""
        return self._value

    @property
    def Language(self) -> "PatternLanguage":
        return self._language_reference

    @property
    def max_pattern(self):  # TODO: Refactor, this should not be in the new Pattern class
        return self.Language.max_pattern

    def test_uptodate(self, raise_exception: bool = True) -> bool:
        if self._language_hash == hash(self.Language):
            return True

        try:
            is_uptodate = self.Language.isequal(self, self.Language(self))
        except ImpossiblePatternError:
            is_uptodate = False

        if not is_uptodate and raise_exception:
            raise ObsoletePatternError(self.Language.stringify_pattern(self))
        return is_uptodate

    def __and__(self, other: Self) -> Self:
        """A shorthand for self.meet(other)... which is a shorthand for self.language.meet(self, other)"""
        for p in [self, other]: p.test_uptodate()
        return self.Language.meet(self, other)

    def __or__(self, other: Self) -> Self:
        """A shorthand for self.join(other) which is a shorthand for self.language.join(self, other)"""
        for p in [self, other]: p.test_uptodate()
        return self.Language.join(self, other)

    def __sub__(self, other):
        """A shorthand for self.subtract(other) which is a shorthand for self.language.subtract(self, other)"""
        for p in [self, other]: p.test_uptodate()
        return self.Language.difference(self, other)

    def __len__(self) -> int:
        """A shorthand for self.language.length(self)"""
        self.test_uptodate()
        return self.Language.length(self)

    def __eq__(self, other: Self) -> bool:
        """A shorthand for self.language.isequal(self, other)"""
        for p in [self, other]: p.test_uptodate()
        return self.Language.isequal(self, other)

    def __le__(self, other: Self) -> bool:
        """A shorthand for self.language.issubpattern(self, other)"""
        for p in [self, other]: p.test_uptodate()
        return self.Language.issubpattern(self, other)

    def __lt__(self, other: Self) -> bool:
        """A shorthand for self.language.issubpattern_proper(self, other)"""
        for p in [self, other]: p.test_uptodate()
        return self.Language.issubpattern_proper(self, other)

    def __hash__(self) -> int:
        """A shorthand for self.language.hash_pattern(self)"""
        self.test_uptodate()
        return self.Language.hash_pattern(self)

    def __format__(self, format_spec) -> str:
        """A shorthand for self.language.format(self, format_spec)"""
        self.test_uptodate()
        return self.Language.format_pattern(self, format_spec)

    def __str__(self) -> str:
        """A shorthand for self.language.pattern_to_string(self)"""
        self.test_uptodate()
        return self.Language.stringify_pattern(self)

    def __repr__(self) -> str:
        """A shorthand for self.language.repr_pattern(self)"""
        self.test_uptodate()
        return self.Language.repr_pattern(self)