import re
from collections import deque
from collections.abc import Collection, Generator
from functools import reduce
from typing import Iterable, TypeVar, Literal, Union

from matplotlib import pyplot as plt

from paspailleur.patterns.languages.decorators import require_bounds, pattern_property, pattern_method
from paspailleur.patterns.languages.pattern_language import PatternLanguage, Pattern
from paspailleur.patterns.pattern_errors import ImpossiblePatternError
from paspailleur.patterns.languages.plotters import plot_wordcloud

TPattern = TypeVar('TPattern', bound=Pattern)


class NgramSetLanguage(PatternLanguage):
    """
    Pattern Language adapted to NgramSet patterns where every "real-world" object is described by a set of ngrams.
    For example, a movie review can be described by (i.e. can contain) a set of ngrams: {"must see", "amazing", "I've never seen anything like this"}.

    If an object is described by a single ngram `x`, we say that it is described by a singleton set `{x}`.
    """
    TValue = frozenset[tuple[str, ...]]
    TProtoValue = Union[str, Iterable[str]]

    ######################################
    # Properties of the Pattern Language #
    ######################################
    def __init__(self, *, words_universe: Iterable[str] = None,
                 # maximal_ngrams: TProtoValue = None,
                 stopwords: Iterable[str] = tuple(), separator: str = ' ', name: str = 'NgramSetLanguage'):
        super().__init__(name=name)
        self.separator = separator
        self.stopwords = stopwords
        self.words_universe = words_universe
        self.maximal_ngrams = None # maximal_ngrams


    @property
    def words_universe(self) -> frozenset[str]:
        return self._words_universe

    @words_universe.setter
    def words_universe(self, value):
        self._words_universe = None
        if value is None:
            return

        not_strings = {w for w in value if not isinstance(w, str)}
        if not_strings:
            raise ValueError(f"Passed words_universe contains non-string values: {not_strings}. "
                             f"Please convert them into strings manually.")
        self._words_universe = frozenset(value)

    @property
    def maximal_ngrams(self) -> frozenset[tuple[str, ...]]:
        return self._maximal_ngrams

    @maximal_ngrams.setter
    def maximal_ngrams(self, value):
        self._maximal_ngrams = None
        if value is None:
            return
        if isinstance(value, str):
            value = self.parse_string_description(value)
        value = self.preprocess_value(value)
        self._maximal_ngrams = frozenset(self._maximal_atoms(value))

        words = {word for ngram in value for word in ngram}
        self.words_universe = (words & self.words_universe) if self.words_universe is not None else words

    @property
    def stopwords(self) -> frozenset[str]:
        return self._stopwords

    @stopwords.setter
    def stopwords(self, value):
        self._stopwords = frozenset(value)

    @property
    def min_pattern(self) -> Pattern:
        """Return the smallest possible NgramSet pattern, i.e. the one with no ngrams"""
        return self(set())

    @property
    @require_bounds
    def max_pattern(self) -> Pattern:
        """Return the greatest possible NgramSet pattern, i.e. the one containing all maximal ngrams"""
        return self(self.maximal_ngrams)

    ######################################
    # Operations with a Pattern Language #
    ######################################
    def fit(self, X: dict[str, TProtoValue]):
        """Set Language parameters according to the data `X`"""
        self.words_universe = None
        self.maximal_ngrams = None

        ngram_patterns = {self(x) for x in X.values()}
        #self.maximal_ngrams = self.join(*ngram_patterns).value
        #self.words_universe = reduce(frozenset.union, self.maximal_ngrams, frozenset())
        self.words_universe = {word for ngrams in ngram_patterns for ngram in ngrams.value for word in ngram}
        return self

    def _maximal_atoms(self, atoms: Iterable[tuple[str, ...]]) -> set[tuple[str, ...]]:
        atoms = sorted(atoms, key=lambda ngram: len(ngram), reverse=True)
        for i in range(len(atoms)):
            if i >= len(atoms): break
            cur_atom = atoms[i]
            atoms[i+1:] = [other for other in atoms[i+1:] if not self._leq_atom(other, cur_atom)]
        return set(atoms)

    def _leq_atom(self, a: tuple[str, ...], b: tuple[str, ...]) -> bool:
        if a == b: return True
        if len(a) >= len(b): return False

        if not set(a) <= set(b): return False
        contains_subngram = any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))
        return contains_subngram

    @require_bounds
    def atomic_patterns_generator(self, controlled: bool = False) -> Generator[tuple[Pattern, set[Pattern]], bool, None]:
        words = list(self.words_universe)
        queue = deque([(w,) for w in words])
        following_words = {word: {other for other in words} for word in words}
        forbidden = []
        while queue:
            sequence = queue.popleft()
            #if not any(self._leq_atom(sequence, maxgram) for maxgram in self._maximal_ngrams):
            #    continue

            if any(self._leq_atom(bad, sequence) for bad in forbidden): continue

            atom = self.PatternClass({sequence})
            if atom.value:  # non a tautology, i.e. is not composed of stopwords
                subatoms = {self.PatternClass({sequence[:-1]}), self.PatternClass({sequence[1:]})} - {self.PatternClass(set())}
                to_continue = yield atom, subatoms
                if controlled and to_continue is False:
                    forbidden.append(sequence)

                if len(sequence) == 2 and controlled and not to_continue:
                    following_words[sequence[0]].remove(sequence[1])

            #queue.extend([sequence + (w,) for w in words])
            queue.extend([sequence + (w,) for w in following_words[sequence[-1]]])

    #########################
    # Creation of a Pattern #
    #########################
    def parse_string_description(self, description: str) -> TProtoValue:
        """Transform a string into a value that could be used to make an NgramSet pattern"""
        try:
            parsed_value = super().parse_string_description(description)
        except Exception as e:
            parsed_value = None

        if parsed_value is None and isinstance(description, str):
            parsed_value = [description]

        if parsed_value is not None and isinstance(parsed_value, Collection):
            parsed_value = [v.strip().split(self.separator) for v in parsed_value]
            return frozenset(map(tuple, parsed_value))

        raise ValueError(f"{self} cannot parse string {description} into a value")

    def preprocess_value(self, value: TProtoValue) -> TValue:
        """Transform a proto-value into a valid NgramSet value"""
        value = [re.sub(r" +", " ", v).strip().split(self.separator) if isinstance(v, str) else v for v in value]
        value: list[tuple[str, ...]] = [tuple(ngram) for ngram in value if not set(ngram) <= self.stopwords]

        not_strings = {word for ngram in value for word in ngram if not isinstance(word, str)}
        if not_strings:
            raise ValueError(f"Ngrams in value {value} contain non-string 'words': {not_strings}. "
                             f"Manually convert the said words into strings to be able to create NgramSets.")

        if self.words_universe is not None:
            for ngram in value:
                if not set(ngram) <= self.words_universe:
                    raise ImpossiblePatternError(
                        f"Passed ngram '{self.separator.join(ngram)}' contains words {set(ngram)-set(self.words_universe)} not found in `words_universe` of {self}"
                    )

        if self.maximal_ngrams is not None:
            for ngram in value:
                if not any(self._leq_atom(ngram, max_ngram) for max_ngram in self.maximal_ngrams):
                    raise ImpossiblePatternError(
                        f"Passed ngram '{self.separator.join(ngram)}' is not bounded by any of the `maximal_ngrams` of {self}"
                    )

        return frozenset(map(tuple, value))

    ##################################
    # Operations on a single Pattern #
    ##################################
    @pattern_property
    def length(self, pattern: Pattern) -> int:
        """Number of ngrams in the NgramSet"""
        return len(pattern.value)

    @pattern_method
    def atomise(self, pattern: Pattern, atoms_configuration: Literal['min', 'max'] = 'min') -> set[Pattern]:
        """Split NgramSet pattern into a set of singleton ngram patterns.

        Parameters
        ----------
        pattern : Pattern
            The pattern to split.
        atoms_configuration: Literal['min', 'max'], Default 'min'
            If set to 'min', then return the set of individual ngrams from the value of the original pattern.
            If set to 'max', the return all sub-ngrams that can only be found in the original pattern.
        """
        if atoms_configuration == 'min':
            return {self([ngram]) for ngram in pattern.value}

        # atoms_configuration == 'max'
        atoms = set()
        for ngram in pattern.value:
            for atom_size in range(1, len(ngram) + 1):
                atoms |= {ngram[i:i + atom_size] for i in range(len(ngram) - atom_size + 1)}

        return {self([atom]) for atom in atoms}

    ###################################
    # Operations on multiple Patterns #
    ###################################
    @pattern_method
    def meet(self, *patterns: Pattern) -> Pattern:
        """Find the set of maximal common sub-ngrams of `patterns`"""
        if len(patterns) == 0:
            return self.max_pattern

        common_atoms: set[Pattern] = reduce(set.intersection, (self.atomise(p, 'max') for p in patterns))
        common_ngrams = {next(iter(p.value)) for p in common_atoms}
        max_common_ngrams = self._maximal_atoms(common_ngrams)
        return self(max_common_ngrams)

    @pattern_method
    def join(self, *patterns: Pattern) -> Pattern:
        """Find the set of the minimal common super-ngrams of `patterns`"""
        if len(patterns) == 0:
            return self.min_pattern
        common_ngrams = reduce(frozenset.union, self.values(*patterns))
        max_common_ngrams = self._maximal_atoms(common_ngrams)
        return self(max_common_ngrams)

    @pattern_method
    def issubpattern(self, pattern: Pattern, other: Pattern) -> bool:
        """Test if `pattern` is less precise (or equal) than `other`,

        i.e. if all ngrams of `pattern` are covered by some ngrams of `other`
        """
        return all(any(self._leq_atom(ngram, other_ngram) for other_ngram in other.value) for ngram in pattern.value)

    @pattern_method
    def difference(self, pattern: Pattern, *others: Pattern) -> Pattern:
        """Find ngrams from `pattern` that cannot be found in `others`"""
        atoms_diff = self.atomise(pattern, 'max') - reduce(set.union, (self.atomise(p, 'max') for p in others))
        diff = self.join(*atoms_diff)
        if diff >= pattern:
            return self(pattern)
        return diff

    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def _stringify_value(self, value: TValue) -> str:
        ngrams = sorted(value, key=lambda ngram: (-len(ngram), ngram))
        ngrams_verb = [self.separator.join(ngram) for ngram in ngrams]
        return "{" + str(ngrams_verb)[1:-1] + "}"

    def _repr_value(self, value: TValue) -> str:
        ngrams = sorted(value, key=lambda ngram: (-len(ngram), ngram))
        ngrams_verb = [self.separator.join(ngram) for ngram in ngrams]
        return "{" + repr(ngrams_verb)[1:-1] + "}"

    def _format_value(self, value: TValue, spec: str) -> str:
        ngrams = sorted(value, key=lambda ngram: (-len(ngram), ngram))
        ngrams_verb = [self.separator.join(ngram) for ngram in ngrams]
        return f"{ngrams_verb:{spec}}"

    @pattern_method
    def plot(
            self, pattern: Pattern,
            ax: plt.Axes = None, superpattern: Pattern = None,
            random_state=42, scale_font_with_length: bool = True,
            **kwargs
    ) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        superpattern = pattern if superpattern is None else superpattern
        assert pattern <= superpattern, (f'Foreground pattern must be more precise than the visualised one. '
                                            f'Got {superpattern=} when visualising {pattern=}')

        texts = [self.separator.join(ngram) for ngram in pattern.value]
        background_texts = [self.separator.join(ngram) for ngram in superpattern.value]
        plot_wordcloud(ax=ax, texts=texts, background_texts=background_texts, random_state=random_state, scale_font_with_length=scale_font_with_length)
