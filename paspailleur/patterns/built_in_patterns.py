import math
from copy import deepcopy
from typing import Collection, Optional, Type, Literal, TypeVar

import numpy as np
from frozendict import frozendict
import re

from matplotlib import pyplot as plt

from paspailleur.patterns.languages.categoryset_language import CategorySetLanguage
from paspailleur.patterns.languages.interval_language import IntervalLanguage, ClosedIntervalLanguage
from paspailleur.patterns.languages.itemset_language import ItemSetLanguage
from paspailleur.patterns.pattern import Pattern

Self = TypeVar('Self')

ItemSetPattern = ItemSetLanguage().PatternClass
CategorySetPattern = CategorySetLanguage().PatternClass
IntervalPattern = IntervalLanguage().PatternClass
ClosedIntervalPattern = ClosedIntervalLanguage().PatternClass


class NgramSetPattern(Pattern):
    """
    A class representing a set of n-grams as a pattern.

    Attributes
    ..........
    PatternValueType:
        The type of the pattern's value, which is a frozenset of tuples.
    StopWords: set[str]
        A set of exclusively stop words to be excluded from the n-grams.
        But if a set has both stop words and non stop words it is kept in the analysis

    Properties
    ..........
    atomic_patterns
        Return the set of all less precise patterns that cannot be obtained by intersection of other patterns.
    min_pattern
        Return the minimal possible pattern for the n-gram set pattern.    
    
    Examples
    --------
    >>> p1 = NgramSetPattern({('hello', 'world')})  # explicit way to define a pattern with a single "hello world" ngram
    >>> p2 = NgramSetPattern('hello world')  # simplified way to define {'hello world'} pattern
    >>> print(p1 == p2)
    True
    >>> p3 = NgramSetPattern( {('hello', 'world'), ('foo',), ('bar',) } )  # explicit way to define a pattern with 3 ngrams
    >>> p4 = NgramSetPattern(['hello world', 'foo', 'bar'])  # simplified way to define a pattern with 3 ngrams 
    >>> print(p3 == p4)
    True
    """
    PatternValueType = frozenset[tuple[str, ...]]
    StopWords: set[str] = frozenset()

    def __repr__(self) -> str:
        """
        Return a string representation of the n-gram set pattern.

        Returns
        -------
        representation: str
            The string representation of the n-gram set pattern.

        Examples
        --------
        >>> p = NgramSetPattern({('hello', 'world')})
        >>> repr(p)
        "{'hello world'}"
        """
        ngrams = sorted(self.value, key=lambda ngram: (-len(ngram), ngram))
        ngrams_verb = [' '.join(ngram) for ngram in ngrams]
        pattern_verb = "{'" + "', '".join(ngrams_verb) + "'}"
        return pattern_verb

    @classmethod
    def parse_string_description(cls, value: str) -> PatternValueType:
        """
        Parse a string description into an n-gram set pattern value.

        Parameters
        ----------
        value: str
            The string description of the n-gram set pattern.

        Returns
        -------
        parsed: PatternValueType
            The parsed n-gram set pattern value.

        Raises
        ------
        ValueError
            If the value cannot be parsed into an NgramSetPattern.

        Examples
        --------
        >>> NgramSetPattern.parse_string_description("{'hello world', 'foo bar'}")
        frozenset({('hello', 'world'), ('foo', 'bar')})
        """
        try:
            parsed_value = super().parse_string_description(value)
        except Exception as e:
            parsed_value = None

        if parsed_value is None and isinstance(value, str):
            parsed_value = [value]

        if parsed_value is not None and isinstance(parsed_value, Collection):
            parsed_value = [v.strip().split(' ') for v in parsed_value]
            return frozenset(map(tuple, parsed_value))

        raise ValueError(f'Value {value} cannot be preprocessed into {cls.__name__}')

    @classmethod
    def preprocess_value(cls, value) -> PatternValueType:
        """
        Preprocess the value before storing it in the n-gram set pattern.

        Parameters
        ----------
        value:
            The value to preprocess.

        Returns
        -------
        value: PatternValueType
            The preprocessed value as a frozenset of tuples.

        Examples
        --------
        >>> NgramSetPattern.preprocess_value(['hello world', 'foo'])
        frozenset({('hello', 'world'), ('foo',)})
        """
        value = [re.sub(r" +", " ", v).strip().split(' ') if isinstance(v, str) else v for v in value]
        value = [ngram for ngram in value if not set(ngram) <= cls.StopWords]
        return frozenset(map(tuple, value))

    def __len__(self) -> int:
        """
        Return the number of n-grams in the n-gram set pattern.

        Returns
        -------
        count: int
            The number of n-grams.

        Examples
        --------
        >>> len(NgramSetPattern([('hello', 'world')]))
        1
        >>> len(NgramSetPattern(['hello', 'world']))
        2
        >>> len(NgramSetPattern([('hello', 'world', 'foo')]))
        1
        >>> len(NgramSetPattern([('hello', 'world'), ('foo')]))
        2
        >>> len(NgramSetPattern(['hello', 'world', 'foo']))
        3
        """
        return len(self.value)

    def __and__(self, other: Self) -> Self:
        """
        Return the intersection of self and another n-gram set pattern.

        Parameters
        ----------
        other: Self
            Another n-gram set pattern to intersect with.

        Returns
        -------
        Self
            The intersected n-gram set pattern.
            The most precise pattern that is less precise than both self and other

        Examples
        --------
        >>> p1 = NgramSetPattern({('hello', 'world')})
        >>> p2 = NgramSetPattern({('hello', 'world'), ('foo',)})
        >>> p1 & p2
        {'hello world'}
        """
        common_ngrams: list[tuple[str, ...]] = []
        for ngram_a in self.value:
            words_pos_a = dict()
            for i, word in enumerate(ngram_a):
                words_pos_a[word] = words_pos_a.get(word, []) + [i]

            for ngram_b in other.value:
                if ngram_a == ngram_b:
                    common_ngrams.append(ngram_a)
                    continue

                for j, word in enumerate(ngram_b):
                    if word not in words_pos_a:
                        continue
                    # word in words_a
                    for i in words_pos_a[word]:
                        ngram_size = next(
                            s for s in range(len(ngram_b)+1)
                            if i+s >= len(ngram_a) or j+s >= len(ngram_b) or ngram_a[i+s] != ngram_b[j+s]
                        )

                        common_ngrams.append(ngram_a[i:i+ngram_size])

        # Delete common n-grams contained in other common n-grams
        common_ngrams = sorted(common_ngrams, key=lambda ngram: len(ngram), reverse=True)
        for i in range(len(common_ngrams)):
            n_ngrams = len(common_ngrams)
            if i == n_ngrams:
                break

            ngram = common_ngrams[i]
            ngrams_to_pop = (j for j in reversed(range(i + 1, n_ngrams))
                             if self._issubngram(common_ngrams[j], ngram))
            for j in ngrams_to_pop:
                common_ngrams.pop(j)

        return self.__class__(frozenset(common_ngrams))

    def __or__(self, other: Self) -> Self:
        """
        Return the union of self and another n-gram set pattern.

        Parameters
        ----------
        other: Self
            Another n-gram set pattern to union with.

        Returns
        -------
        Self
            The union of the two n-gram set patterns.
            The least precise pattern that is more precise than both self and other

        Examples
        --------
        >>> p1 = NgramSetPattern({('hello',)})
        >>> p2 = NgramSetPattern({('world',)})
        >>> p1 | p2
        {'hello', 'world'}
        """
        return self.__class__(self.filter_max_ngrams(self.value | other.value))

    def __sub__(self, other: Self) -> Self:
        """
        Return the NgramSetPattern that contains the items that can be found in self but not in other.

        Parameters
        ----------
        other: Self
            Another n-gram set pattern to subtract from self.

        Returns
        -------
        Self
            The resulting n-gram set pattern after subtraction.

        Examples
        --------
        >>> p1 = NgramSetPattern({('hello',)}, {('world',)})
        >>> p2 = NgramSetPattern({('world',)})
        >>> p1 - p2
        {'hello'}
        """
        if self == other:
            return self.min_pattern

        return self.__class__(self.filter_max_ngrams(self.value - other.value))

    @staticmethod
    def _issubngram(ngram_a: tuple[str], ngram_b: tuple[str])-> bool:
        """
        Check if ngram_a is a sub-ngram of ngram_b.

        Parameters
        ----------
        ngram_a: tuple[str]
            The n-gram to check if it is a sub-ngram.
        ngram_b: tuple[str]
            The n-gram to check against.

        Returns
        -------
        is_sub: bool
            True if ngram_a is a sub-ngram of ngram_b, False otherwise.

        Examples
        --------
        >>> NgramSetPattern._issubngram(('hello',), ('hello', 'world'))
        True
        """
        if len(ngram_a) > len(ngram_b):
            return False
        return any(ngram_b[i:i + len(ngram_a)] == ngram_a for i in range(len(ngram_b) - len(ngram_a) + 1))

    @classmethod
    def filter_max_ngrams(self, ngrams: PatternValueType) -> PatternValueType:
        """
        Filter maximal n-grams from the set of n-grams.

        Parameters
        ----------
        ngrams: PatternValueType
            The set of n-grams to filter.

        Returns
        -------
        maximal_ngrams: PatternValueType
            The filtered set of maximal n-grams, excluding the rest.

        Examples
        --------
        >>> NgramSetPattern.filter_max_ngrams({('hello',), ('hello', 'world')})
        frozenset({('hello', 'world')}) # it filters out hello beacause there is a greater N-gram
        """
        ngrams = sorted(ngrams, key=lambda ngram: len(ngram), reverse=True)
        i = 0
        while i < len(ngrams):
            if any(self._issubngram(ngrams[i], other) for other in ngrams[:i]):
                ngrams.pop(i)
                continue
            i += 1
        return frozenset(ngrams)

    def atomise(self, atoms_configuration: Literal['min', 'max'] = 'min') -> set[Self]:
        """
        Split the pattern into atomic patterns, i.e. the singleton sets of ngrams

        Parameters
        ----------
        atoms_configuration: Literal['min', 'max']
            If set to 'min', then return the set of individual ngrams from the value of the original pattern.
            If set to 'max', the return all sub-ngrams that can only be found in the original pattern.
            Defaults to 'min'.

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
        and by an *order ideal* of atomic patterns (when `atoms_configuration` = 'max').

        """
        if atoms_configuration == 'min':
            return {self.__class__([ngram]) for ngram in self.value}

        # atoms_configuration == 'max':
        atoms = set()
        for ngram in self.value:
            for atom_size in range(1, len(ngram)+1):
                atoms |= {ngram[i:i+atom_size] for i in range(len(ngram)-atom_size+1)}

        return {self.__class__([v]) for v in atoms}


    @property
    def atomic_patterns(self) -> set[Self]:
        """
        Return the set of every individual sub-ngram for each ngram from the given pattern.

        For an NgramSetPattern an atomic pattern is a set containing just one ngram.

        Returns
        -------
        atoms: set[Self]
            A set of atomic patterns derived from the n-grams.

        Examples
        --------
        >>> p1 = NgramSetPattern({('hello', 'world')})
        >>> p1.atomic_patterns
        {{'hello world'}, {'hello'}, {'world'}}
        >>> p2 = NgramSetPattern(["hello world !", "foo"])
        >>> p2.atomic_patterns
        {{'hello world !'}, {'foo'}, {'hello'}, {'!'}, {'hello world'}, {'world !'}, {'world'}}
        """
        return super().atomic_patterns

    @classmethod
    def get_min_pattern(cls) -> Optional[Self]:
        """
        Return the minimal possible pattern for the n-gram set pattern, i.e. empty NgramSet

        Returns
        -------
        min: Optional[Self]
            The minimal n-gram set pattern, which is an empty NgramSet
        
        Examples
        --------
        >>> NgramSetPattern.get_min_pattern
        NgramSetPattern(set())
        """
        return cls([])


    def plot(self,
             ax: plt.Axes = None, superpattern: Self = None,
             random_state=42, scale_font_with_length: bool = True,
             **kwargs) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        ax = plt.gca() if ax is None else ax

        superpattern = self if superpattern is None else self.__class__(superpattern)
        assert superpattern >= self, (f'Foreground pattern must be more precise than the visualised one. '
                                            f'Got {superpattern=} when visualising {self}')


        from wordcloud import WordCloud
        wc = WordCloud(background_color="white", repeat=False, random_state=random_state)
        freqs = {
            ' '.join(ngram): 1 / len(ngram)
            if scale_font_with_length else 1
            for ngram in superpattern.value
        }
        wc.generate_from_frequencies(freqs)
        activated = {' '.join(ngram) for ngram in self.value}
        wc.layout_ = [entry[:-1]+(entry[-1] if entry[0][0] in activated else 'lightgray',) for entry in wc.layout_]

        ax.axis('off')
        ax.imshow(wc, interpolation="bilinear")


class CartesianPattern(Pattern):
    """
    A class representing a Cartesian product of multiple dimensions as a pattern.

    Attributes
    ..........
    PatternValueType:
        The type of the pattern's value, which is a frozendict mapping dimension names to Pattern instances.
    DimensionTypes: dict[str, Type[Pattern]]
        Optional mapping from dimension names to specific Pattern types for parsing.
    
    Properties
    ..........
    atomic_patterns
        Return the set of all less precise patterns that cannot be obtained by intersection of other patterns.
    min_pattern
        Return the minimal possible pattern for the Cartesian pattern.
    max_pattern
        Return the maximal atomic patterns of the Cartesian pattern.
    maximal_atoms
        Return the maximal atomic patterns of the Cartesian pattern.
    """
    PatternValueType = frozendict[str, Pattern]
    DimensionTypes: dict[str, Type[Pattern]] = None  # required for parsing stings of dimensional patterns

    def __repr__(self) -> str:
        """
        Return a string representation of the Cartesian pattern.

        Returns
        -------
        representation: str
            A string representing the dictionary form of the Cartesian pattern.

        Examples
        --------
        >>> repr(CartesianPattern({'x': Pattern('A'), 'y': Pattern('B')}))
        "{'x': Pattern('A'), 'y': Pattern('B')}"
        """
        return repr(dict(self.value))

    @classmethod
    def preprocess_value(cls, value) -> PatternValueType:
        """
        Preprocess the value before storing it in the Cartesian pattern.

        Parameters
        ----------
        value: dict
            A dictionary mapping dimension names to pattern descriptions or Pattern instances.

        Returns
        -------
        value: PatternValueType
            The preprocessed frozendict of dimension names to Pattern instances.

        Raises
        ------
        AssertionError
            If required dimension types are missing or unprocessable.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...     DimensionTypes = {
        ...         'age': IntervalPattern,
        ...         'name': NgramSetPattern,
        ...         'personal qualities': ItemSetPattern
        ...     }
        >>> PersonPattern.preprocess_value({
        ...    'age': 20,
        ...    'name': 'Jean-Francois Martin',
        ...    'personal qualities': ['Ambitious', 'Approachable', 'Articulate']
        ... })
        frozendict({
            'age': IntervalPattern((20.0, 20.0)),
            'name': NgramSetPattern({('Jean-Francois',), ('Martin',)}),
            'personal qualities': ItemSetPattern({'Ambitious', 'Approachable', 'Articulate'})
        })
        """
        if cls.DimensionTypes is not None:
            value_new = {}
            for k, v in value.items():
                if isinstance(v, cls.DimensionTypes[k]):
                    value_new[k] = v
                    continue
                try:
                    value_new[k] = cls.DimensionTypes[k](v)
                except ValueError as e:
                    raise ValueError(f"Error when initialising value {v} for dimension {k}: {e}")
            value = value_new
        else:  # cls.DimensionTypes are not defined
            non_processed_dimensions = {k for k, v in value.items() if not isinstance(v, Pattern)}
            assert not non_processed_dimensions, \
                f"Cannot preprocess dimensions {non_processed_dimensions} of CartesianPattern given by {value}. " \
                f"Either convert these dimensional descriptions to Pattern classes " \
                f"or define `{cls.__name__}.DimensionTypes` class variable."

        value = dict(value)
        for k in list(value):
            if value[k].min_pattern is not None and value[k] == value[k].min_pattern:
                del value[k]
        keys_order = sorted(value)
        return frozendict({k: value[k] for k in keys_order})

    def __and__(self, other: Self) -> Self:
        """
        Return the intersection of self and another Cartesian pattern. Or the intersection of patterns for every dimension.

        Parameters
        ----------
        other: Self
            Another Cartesian pattern to intersect with.

        Returns
        -------
        Self
            The most precise pattern that is less precise than both self and other.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
            DimensionTypes = {
                'age': IntervalPattern,
                'name': NgramSetPattern
                }
        >>> p1 = PersonPattern({'age': "[20, 40]", 'name': "John Smith"})
        >>> p2 = PersonPattern({'age': "[30, 50]", 'name': "Smith"})
        >>> p1 & p2
        {'age': [20.0, 50.0], 'name': {'Smith'}}
        """
        return self.__class__({k: self.value[k] & other.value[k] for k in set(self.value) & set(other.value)})

    def __or__(self, other: Self) -> Self:
        """
        Return the union of self and another Cartesian pattern.

        Parameters
        ----------
        other: Self
            Another Cartesian pattern to union with.

        Returns
        -------
        Self
            The least precise pattern that is more precise than both self and other.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...    DimensionTypes = {
        ...        'age': IntervalPattern,
        ...        'name': NgramSetPattern
        ...    }
        >>> p1 = PersonPattern({'age': "[20, 40]", 'name': "John Smith"})
        >>> p2 = PersonPattern({'age': "[30, 50]", 'name': "Smith"})
        >>> p1 | p2
        {'age': [30.0, 40.0], 'name': {'John Smith'}}
        """
        keys_a, keys_b = set(self.value), set(other.value)
        left_keys, common_keys, right_keys = keys_a-keys_b, keys_a & keys_b, keys_b - keys_a
        join = {k: self.value[k] | other.value[k] for k in common_keys}
        join |= {k: self.value[k] for k in left_keys} | {k: other.value[k] for k in right_keys}
        return self.__class__(join)

    def __sub__(self, other: Self) -> Self:
        """
        Return the CartesianPattern that contains the items that can be found in self but not in other.

        Parameters
        ----------
        other: Self
            Another Cartesian pattern to subtract from self.

        Returns
        -------
        Self
            The least precise pattern such that (self - other) | other == self.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...    DimensionTypes = {
        ...        'age': IntervalPattern,
        ...        'name': NgramSetPattern
        ...    }
        >>> p1 = PersonPattern({'age': "[20, 40]", 'name': "John Smith"})
        >>> p2 = PersonPattern({'age': "[20, 40]", 'name': "John Smith"}) 
        >>> p1 - p2
        {'name': {'John Smith'}}
        """
        if self == other:
            return self.min_pattern

        return self.__class__({k: (v - other.value[k]) if k in other.value else v for k, v in self.value.items()})


    def atomise(self, atoms_configuration: Literal['min', 'max'] = 'min') -> set[Self]:
        """
        Split the pattern into atomic patterns, i.e. the union of atomic patterns computed for each dimension

        Parameters
        ----------
        atoms_configuration: Literal['min', 'max']
            Whether to output the maximal set of atomic patterns for each dimension (if set to 'max') or
            the minimal set of atomic patterns for each dimension (if set to 'min').
            Defaults to 'min'.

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
        and by an *order ideal* of atomic patterns (when `atoms_configuration` = 'max').

        """
        return {self.__class__({k: atom}) for k, pattern in self.value.items()
                for atom in pattern.atomise(atoms_configuration)}

    @property
    def atomic_patterns(self) -> set[Self]:
        """
        Return the set of atomic patterns of a CartesianPattern which is the union of sets of atomic patterns per its every dimension

        Returns
        -------
        atoms: set[Self]
            A set of atomic Cartesian patterns.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...    DimensionTypes = {
        ...        'age': IntervalPattern,
        ...        'name': NgramSetPattern
        ...    }
        >>> p1 = PersonPattern({'age': "[20, 40]", 'name': "John Smith"})
        >>> atoms = p1.atomic_patterns
        >>> for atom in atoms:
        ...     print(atom)
        {'name': {'John Smith'}}
        {'name': {'Smith'}}
        {'name': {'John'}}
        {'age': <= 40.0}
        {'age': >= 20.0}
        {}
        {'name': {'John Smith'}}
        """
        return super().atomic_patterns

    def __len__(self) -> int:
        """
        Return the minimal number of atomic patterns required to generate the Cartesian pattern.

        Returns
        -------
        count: int
            The total number of atomic subpatterns across all dimensions.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...    DimensionTypes = {
        ...        'age': IntervalPattern,
        ...        'name': NgramSetPattern
        ...    }
        >>> p1 = PersonPattern({'age': "[20, 40]", 'name': "John Smith"})
        >>> len(p1)
        3
        """
        return sum(len(subpattern) for subpattern in self.value.values())

    @classmethod
    def get_min_pattern(cls) -> Optional[Self]:
        """
        Return the minimal possible pattern for the Cartesian pattern that contains min patterns per every dimension.

        Returns
        -------
        min: Optional[Self]
            The minimal Cartesian pattern or None if any subpattern has no minimum.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...    DimensionTypes = {
        ...        'age': IntervalPattern,
        ...        'name': NgramSetPattern
        ... }
        >>> PersonPattern.get_min_pattern()
        {}  # Stands for `PersonPattern({'age': '[-inf, +inf]', 'name': set()})`
        """
        if cls.DimensionTypes is None:
            return None

        min_patterns = {dim: dtype.get_min_pattern() for dim, dtype in cls.DimensionTypes.items()}
        if any(v is None for v in min_patterns.values()):
            return None

        return cls(min_patterns)

    @classmethod
    def get_max_pattern(cls) -> Optional[Self]:
        """
        Return the maximal possible pattern for the Cartesian pattern that contains max patterns per every dimension

        Returns
        -------
        max: Optional[Self]
            The maximal Cartesian pattern or None if any subpattern has no maximum.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...    DimensionTypes = {
        ...        'age': IntervalPattern,
        ...        'name': NgramSetPattern
        ...    }
        >>> PersonPattern.get_max_pattern()
        None  # because max_pattern for dimension 'name' is not defined
        """
        if cls.DimensionTypes is None:
            return None
        max_patterns_per_dim = {dimension: dtype.get_max_pattern() for dimension, dtype in cls.DimensionTypes.items()}
        if any(max_pattern is None for max_pattern in max_patterns_per_dim.values()):
            return None

        return cls(max_patterns_per_dim)


    @property
    def maximal_atoms(self) -> Optional[set[Self]]:
        """
        Return the maximal atomic patterns of the Cartesian pattern.

        Returns
        -------
        max_atoms: Optional[set[Self]]
            A set of maximal atomic Cartesian patterns.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...     DimensionTypes = {
        ...         'age': IntervalPattern,
        ...         'name': NgramSetPattern,
        ...         'personal qualities': ItemSetPattern
        ...     }
        >>> p = PersonPattern({
        ...    'age': "[25, 35]",
        ...    'name': "Alice Johnson",
        ...    'personal qualities': ['Thoughtful', 'Curious']
        ... })
        >>> for atom in p.maximal_atoms:
        ...     print(atom)
        {'age': ø}
        """
        max_atoms = set()
        for k, pattern in self.value.items():
            if pattern.maximal_atoms is None:
                continue
            max_atoms |= {self.__class__({k: atom}) for atom in pattern.maximal_atoms}
        return max_atoms

    def __getitem__(self, item: str) -> Pattern:
        """
        Access a sub-pattern in a specific dimension.

        Parameters
        ----------
        item: str
            The dimension name.

        Returns
        -------
        pattern: Pattern
            The Pattern instance corresponding to the dimension.

        Examples
        --------
        >>> class PersonPattern(CartesianPattern):
        ...    DimensionTypes = {
        ...    'age': IntervalPattern,
        ...    'name': NgramSetPattern,
        ...    'personal qualities': ItemSetPattern
        ...    }
        >>> p = PersonPattern({
        ...    'age': "[25, 35]",
        ...    'name': "Alice Johnson",
        ...    'personal qualities': ['Thoughtful', 'Curious']
        ... })
        >>> print(p['age'])
        [25.0, 35.0]
        >>> print(p['name'])
        {'Alice Johnson'}
        """
        if isinstance(item, int):
            item = list(self.DimensionTypes)[item]

        val = self.value[item] if item in self.value else self.DimensionTypes[item].get_min_pattern()
        return val

    def __iter__(self):
        return iter(self.value.items())

    def plot(
            self, fig=None, axes: list[plt.Axes] = None, n_dimensions_per_row: int = None,
            subpattern: Self = None, superpattern: Self = None,
            dimension_params: dict = None, common_params: dict = None,
            dimension_name_place: Literal['xlabel', 'ylabel', 'title', None] = 'title',
            dimension_name_params: dict = None,
            **kwargs
    ) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        dimension_params = dict() if dimension_params is None else deepcopy(dimension_params)
        common_params = dict() if common_params is None else deepcopy(common_params)
        for dim in self.value:
            if dim not in dimension_params:
                dimension_params[dim] = dict()
        for dim in dimension_params:
            for k, v in common_params.items():
                if k not in dimension_params[dim]:
                    dimension_params[dim][k] = v
        dimension_name_params = dict() if dimension_name_params is None else dimension_name_params

        if axes is None:
            fig = plt.gcf() if fig is None else fig
            n_dimensions_per_row = len(self.value) if n_dimensions_per_row is None else n_dimensions_per_row
            axes = fig.subplots(math.ceil(len(self.value)/n_dimensions_per_row), n_dimensions_per_row)
            if isinstance(axes, plt.Axes):
                axes = [axes]
        if isinstance(axes, np.ndarray):
            axes = axes.flatten()

        for ax in axes[len(self.value):]:
            ax.axis('off')

        subpattern = self.__class__(subpattern) if subpattern is not None else self
        superpattern = self.__class__(superpattern) if superpattern is not None else self

        for dim, ax in zip(self.value, axes):
            self.value[dim].plot(ax=ax, superpattern=superpattern[dim], subpattern=subpattern[dim], **dimension_params[dim])

            if dimension_name_place == 'xlabel':
                ax.set_xlabel(dim, **dimension_name_params)
            if dimension_name_place == 'ylabel':
                ax.set_ylabel(dim, **dimension_name_params)
            if dimension_name_place == 'title':
                ax.set_title(dim, **dimension_name_params)

        if fig: fig.subplots_adjust()


class HyperrectanglePattern(CartesianPattern):
    PatternValueType = frozendict[str, IntervalPattern]
    DimensionTypes: dict[str, Type[IntervalPattern]] = None  # required for parsing stings of dimensional patterns

    def __init__(self, value) -> None:
        super().__init__(value)
        assert {isinstance(dimension_value, IntervalPattern) for dimension_value in self.value.values()}, \
            ("HyperrectanglePattern can only represent multidimensional Interval patterns. "
             f"Received non-interval dimensions: {[k for k in self.value.keys() if not isinstance(self.value[k], IntervalPattern)]}.")

    def preprocess_value(cls, value) -> PatternValueType:
        value_new = dict()
        unprocessed = set()
        for k, v in value.items():
            if isinstance(v, IntervalPattern):
                value_new[k] = v
                continue
            try:
                value_new[k] = IntervalPattern(v)
            except:
                unprocessed.add(k)
        if unprocessed:
            raise ValueError(f"Error when preprocessing HyperrectanglePattern value. "
                             f"The following dimensions could not have been converted to IntervalPattern: {dict([(k, value[k]) for k in unprocessed])}.")
        return frozendict(value_new)


    def plot(
            self, fig=None, axes: list[plt.Axes] = None, n_dimensions_per_row: int = 1,
            dimension_params: dict = None,  common_params: dict = None,
            dimension_name_place: Literal['xlabel', 'ylabel', 'title', None] = 'ylabel',
            dimension_name_params: dict = None,
            **kwargs
    ) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        if dimension_name_params is None and dimension_name_place == 'ylabel':
            dimension_name_params = {'rotation': 0, 'ha': 'right'}
        super().plot(
            fig=fig, axes=axes, n_dimensions_per_row=n_dimensions_per_row,
            dimension_params=dimension_params, common_params=common_params,
            dimension_name_place=dimension_name_place, dimension_name_params=dimension_name_params,
            **kwargs
        )


class RectanglePattern(HyperrectanglePattern):
    def __init__(self, value) -> None:
        super().__init__(value)
        assert len(self.value) == 2, 'RectanglePattern should use exactly two dimensions'

    def plot(
            self, ax: plt.Axes = None, type_: Literal['Rectangle', 'Hyperrectangle'] = 'Rectangle',
            dimensions_order: list[str] = None, xlim: tuple[float, float] = None, ylim: tuple[float, float] = None,
            face_color = 'lightblue', face_alpha = 1, face_zorder = 1, label: str = None,
            edge_color = 'black', edge_linewidth=2, edge_linestyles: tuple[str, str] = ('--', '-'),
            text_loc: str = 'auto',
            **kwargs
    ) -> None:
        if type_ == 'Hyperrectangle':
            super().plot(**kwargs)
            return

        ax = plt.gca() if ax is None else ax
        dimensions_order = list(self.value) if dimensions_order is None else dimensions_order
        xdim, ydim = dimensions_order

        xlim = self.value[xdim]._calc_plot_xlim(xlim)
        ylim = self.value[ydim]._calc_plot_xlim(ylim)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel(xdim)
        ax.set_ylabel(ydim)

        # Visualising the face of the rectangle
        left = max(self.value[xdim].lower_bound, xlim[0])
        right = min(self.value[xdim].upper_bound, xlim[1])
        bottom = max(self.value[ydim].lower_bound, ylim[0])
        top = min(self.value[ydim].upper_bound, ylim[1])

        rect = plt.Rectangle((left, bottom), right - left, top - bottom, linewidth=0,
                                 facecolor=face_color, alpha=face_alpha, zorder=face_zorder, label=label)
        ax.add_patch(rect, )

        # Visualising the edges around the rectangle
        xmin_perc = max(0, (self.value[xdim].lower_bound - xlim[0]) / (xlim[1] - xlim[0]))
        xmax_perc = min(1, (self.value[xdim].upper_bound - xlim[0]) / (xlim[1] - xlim[0]))
        ymin_perc = max(0, (self.value[ydim].lower_bound - ylim[0]) / (ylim[1] - ylim[0]))
        ymax_perc = min(1, (self.value[ydim].upper_bound - ylim[0]) / (ylim[1] - ylim[0]))

        if xlim[0] < left:
            interval = self.value[xdim]
            ax.axvline(left, ymin_perc, ymax_perc,
                       linestyle=edge_linestyles[interval.is_lower_bound_closed], color=edge_color, linewidth=edge_linewidth)

        if right < xlim[1]:
            interval = self.value[xdim]
            ax.axvline(right, ymin_perc, ymax_perc,
                       linestyle=edge_linestyles[interval.is_upper_bound_closed], color=edge_color, linewidth=edge_linewidth)

        if ylim[0] < bottom:
            interval = self.value[ydim]
            ax.axhline(bottom, xmin_perc, xmax_perc,
                       linestyle=edge_linestyles[interval.is_lower_bound_closed], color=edge_color, linewidth=edge_linewidth)

        if top < ylim[1]:
            interval = self.value[ydim]
            ax.axhline(top, xmin_perc, xmax_perc,
                       linestyle=edge_linestyles[interval.is_upper_bound_closed], color=edge_color, linewidth=edge_linewidth)


        # Write the text
        if text_loc:
            if text_loc == 'auto':
                left_width, inner_width, right_width = left - xlim[0], right - left, xlim[1] - right
                max_width = max(left_width, inner_width, right_width)

                text_x_loc = 'left' if left_width == max_width else 'right' if right_width == max_width else 'center'

                bottom_height, inner_height, top_height = bottom - ylim[0], top - bottom, ylim[1] - top
                max_height = max(bottom_height, inner_height, top_height)
                text_y_loc = 'bottom' if bottom_height == max_height else 'top' if top_height == max_height else 'center'

            elif text_loc == 'center':
                text_x_loc, text_y_loc = 'center', 'center'
            else:
                text_y_loc, text_x_loc = text_loc.split()
            assert text_y_loc in {'bottom', 'top', 'center'} and text_x_loc in {'left', 'right', 'center'}, \
                (f"Cannot parse `text_loc` parameter: {text_loc}. "
                 f"Provide first the vertical location (i.e. 'bottom', 'top', or 'center') and "
                 f"then the horisontal location (i.e. 'left', 'right', or 'center').")

            text_x = {'left': left * 0.99, 'right': right * 1.01, 'center': (left+right)/2}[text_x_loc]
            text_y = {'bottom': bottom * 0.99, 'top': top * 1.01, 'center': (bottom+top)/2}[text_y_loc]
            text_ha = {'left': 'right', 'right': 'left', 'center': 'center'}[text_x_loc]
            text_va = {'bottom': 'top', 'top': 'bottom', 'center': 'center'}[text_y_loc]
            ax.text(text_x, text_y, f"{xdim}: {self.value[xdim]}\n{ydim}: {self.value[ydim]}", ha=text_ha, va=text_va)