import ast
from typing import TypeVar, Hashable, Literal, Optional, Self, Callable

from matplotlib import pyplot as plt


TValue = TypeVar("TValue")  # type of pattern.value


class ObsoletePatternError(Exception):
    def __init__(self, pattern: "Pattern"):
        message = (f"Pattern {pattern} might be obsolete:" +
                   "its language has been updated after the pattern has been created."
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

    def __init__(self, value: TValue) -> None:
        self._value = value

    @property
    def value(self) -> TValue:
        """Value of the pattern. Fully defines the 'meaning' of the pattern"""
        return self._value

    @property
    def Language(self) -> "PatternLanguage":
        return self._language_reference

    def test_uptodate(self, raise_exception: bool = True) -> bool:
        if self._language_hash == hash(self.Language):
            return True

        is_uptodate = self.Language.isequal(self, self.Language(self))
        if not is_uptodate and raise_exception:
            raise ObsoletePatternError(self)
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
        return self.Language.subtract(self, other)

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


def pattern_method(func: Callable) -> Callable:
    func._is_pattern_method = True
    return func


def pattern_property(func: Callable) -> Callable:
    func._is_pattern_property = True
    return func


class PatternLanguage:
    """
    Pattern Language class covers all the operations w.r.t. a specific pattern type.
    If a "pattern" is a variable, then "PatternLanguage" is its class/its type.
    """
    TProtoValue = TypeVar("TProtoValue")  # value from which a pattern can be constructed

    ######################################
    # Properties of the Pattern Language #
    ######################################
    def __init__(self, name: str = "PatternLanguage"):
        self._pattern_class = None
        self.name = name

    @property
    def PatternClass(self) -> type[Pattern]:
        if self._pattern_class is None or self._pattern_class._language_hash != hash(self):
            self._build_pattern_class()
        return self._pattern_class

    def __hash__(self) -> int:
        """Hash value of the Pattern Language defined by its parameters"""
        return hash((self.name,))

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

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}('{self.name}')"

    def __str__(self) -> str:
        return f"PatternLanguage '{self.name}'"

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
            if hasattr(method, "_is_pattern_method"):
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
            if hasattr(method, "_is_pattern_property"):
                properties[methodname] = method

        return properties

    ###################################
    # Operations on multiple Patterns #
    ###################################
    def meet(self, *patterns: PatternClass) -> PatternClass:
        """Find the maximal common subpattern of `patterns`

        The resulting "meet" pattern is smaller (i.e. less precise) than all the input patterns,
        but is greater than all the other patterns that are smaller than all the input patterns
        (so it is the greatest lower bound of `patterns`, aka the infimum of `patterns`).
        """
        raise NotImplementedError

    def join(self, *patterns: PatternClass) -> PatternClass:
        """Find the minimal common superpattern of `patterns`

        The resulting "join" pattern is greater (i.e. more precise) than all the input patterns,
        but is smaller than all the other patterns that are greater than all the input patterns
        (so it is the least upper bound of `patterns`, aka the supremum of `patterns`).
        """
        raise NotImplementedError

    def subtract(self, base: PatternClass, *subtrahends: PatternClass) -> PatternClass:
        """Minimise `base` pattern by removing `subtrahends` from it (if possible)

        The function might be useful when visualising and printing the patterns.
        For example, when printing implication `p`=>`q` where both `p` and `q` are patterns from the same language,
        one can print `p` => `q-p` as it would be easier to read.
        (Here `q-p` is a shorthand for `PLanguage.subtract(q, p)`).
        """
        raise NotImplementedError

    def issubpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is smaller (i.e. less precise, less restrictive) than or equal to the `other` one.

        The operation is reflexive, that is `issubpattern(pattern, pattern)` should always give `True`.
        """
        raise NotImplementedError

    def issubpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is smaller (i.e. less precise, less restrictive) than the `other` one.

        The operation is irreflexive, that is `issubpattern_proper(pattern, pattern)` should always give `False`.
        """
        raise NotImplementedError

    def issuperpattern(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is greater (i.e. more precise, more restrictive) than or equal to the `other` one.

        The operation is reflexive, that is `issuperpattern(pattern, other)` should always give `True`.
        """
        raise NotImplementedError

    def issuperpattern_proper(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is greater (i.e. more precise, more restrictive) than to the `other` one.

        The operation is irreflexive, that is `issuperpattern_proper(pattern, other)` should always give `False`.
        """
        raise NotImplementedError

    @pattern_method
    def isequal(self, pattern: PatternClass, other: PatternClass) -> bool:
        """Test if `pattern` is equal to the `other` one"""
        return pattern.value == other.value

    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def stringify_pattern(self, pattern: PatternClass) -> str:
        """Return a short string representation of the `pattern`"""
        return str(pattern.value)

    def repr_pattern(self, pattern: PatternClass) -> str:
        """Return a detailed string representation of the `pattern`"""
        return f"{repr(self)}({repr(pattern.value)})"

    def format_pattern(self, pattern: PatternClass, spec: str) -> str:
        """Turn the pattern into a string in an f-string-like manner"""
        return f"{pattern.value:{spec}}"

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

        for methodname, method in self.pattern_methods.items():
            setattr(pattern_class, methodname, to_pattern_func(method))

        for propname, prop in self.pattern_properties.items():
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


    def atomise(self, pattern: PatternClass, atoms_configuration: Literal['min', 'max']) -> set[PatternClass]:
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

    @pattern_property
    def atomic_patterns(self, pattern: PatternClass) -> set[PatternClass]:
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

    def hash_pattern(self, pattern: PatternClass) -> int:
        """Compute the hash value of the `pattern`"""
        return hash(pattern.value)
