import math
from collections.abc import Iterator, Generator
from copy import deepcopy
from functools import reduce
from typing import Literal, Union

import numpy as np
from frozendict import frozendict
from matplotlib import pyplot as plt

from paspailleur.patterns.languages.decorators import require_bounds, pattern_property, pattern_method, NotBoundedError
from paspailleur.patterns.languages.pattern_language import PatternLanguage
from paspailleur.patterns.pattern import Pattern, TValue as DimensionTValue


class CartesianLanguage(PatternLanguage):
    """
    Pattern Language adapted to Cartesian patterns where every pattern is a cartesian product of other pattern classes.
    For example, pattern {"age": 20, "country": "France"} is a cartesian product of IntervalLanguage("Age") and CategorySetLanguage("Country").
    """
    TValue = frozendict[str, DimensionTValue]
    TProtoValue = dict

    def __init__(self, *, dimension_languages: dict[str, PatternLanguage] = None, dimensions_order: list[str] = None, name: str = "CartesianLanguage"):
        super().__init__(name=name)
        self.dimensions_order =  dimensions_order
        self.dimension_languages = dimension_languages

    @property
    def dimensions_order(self) -> tuple[str]:
        return self._dimensions_order if hasattr(self, '_dimensions_order') else None

    @dimensions_order.setter
    def dimensions_order(self, value):
        self._dimensions_order = None
        if value is None:
            return

        not_strings = {dimname for dimname in value if not isinstance(dimname, str)}
        if not_strings:
            raise ValueError(f"All names for dimensions passed in `dimensions_order` should be of type string. "
                             f"Instead received non-string values: {not_strings}")
        if self.dimension_languages is not None:
            diff_dimensions = set(value).symmetric_difference(set(self.dimension_languages))
            if diff_dimensions:
                raise ValueError(f"PatternLanguage already contains `dimension_languages`, so dimension names in `dimensions_order` should reflect the names in `dimension_languages`. "
                                 f"Instead received differing dimension names: {diff_dimensions}")

        self._dimensions_order = tuple(value)

    @property
    def dimension_languages(self) -> frozendict[str, PatternLanguage]:
        if not hasattr(self, '_dimension_languages'): return None
        if self._dimension_languages is None: return None
        return frozendict({k: self._dimension_languages[k] for k in self._dimensions_order})

    @dimension_languages.setter
    def dimension_languages(self, value: dict[str, PatternLanguage]):
        self._dimension_languages = None
        if value is None:
            return

        not_strings = {dimname for dimname in value if not isinstance(dimname, str)}
        if not_strings:
            raise ValueError(f"All names for dimensions passed in `dimension_languages` should be of type string. "
                             f"Instead received non-string values: {not_strings}")
        not_languages = {lang for lang in value.values() if not isinstance(lang, PatternLanguage)}
        if not_languages:
            raise ValueError(f"All languages for dimensions passed in `dimension_languages` should be of type PatternLanguage. "
                             f"Instead received non-language values: {not_languages}")

        if self.dimensions_order is not None:
            diff_dimensions = set(value).symmetric_difference(set(self.dimensions_order))
            if diff_dimensions:
                raise ValueError(f"PatternLanguage already contains `dimensions_order`, so dimension names in `dimension_languages` should reflect the names in `dimensions_order`. "
                                 f"Instead received dimension names: {set(value)}. "
                                 f"The symmetric difference with the original names are: {diff_dimensions} ")

        self._dimension_languages = frozendict(value)
        if self.dimensions_order is None:
            self._dimensions_order = tuple(value.keys())

    @property
    def bounded(self) -> bool:
        if not super().bounded:
            return False
        return all(dimlang.bounded for dimlang in self.dimension_languages.values())

    def __getitem__(self, item: str) -> PatternLanguage:
        if self.dimension_languages is None:
            raise AttributeError(
                f"The dimension languages of {self.__class__.__name__}(...) are not defined "
                f"so we cannot identify dimension {item}. "
                f"Please define the `{self.__class__.__name__}.dimensions_languages` property "
                f"(or equivalently, `{self.__class__.__name__}.dimension_languages` property.")

        if isinstance(item, int):
            if self.dimensions_order is None:
                raise AttributeError(
                    f"The order of dimensions of {self.__class__.__name__}(...) is not defined. "
                    f"So we cannot identify the {item}-th dimension name. "
                    f"Please define the `{self.__class__.__name__}.dimensions_order` property "
                    f"(or equivalently, `{self.__class__.__name__}.dimension_languages` property.")
            item = self.dimensions_order[item]

        return self.dimension_languages[item]


    @property
    def min_pattern(self) -> Pattern:
        """Return the smallest possible Cartesian pattern, i.e. the one with no restrictions along no dimensions"""
        return self(dict())

    @property
    @require_bounds
    def max_pattern(self):
        """Return the greatest possible Cartesian pattern, i.e. the containing maximal restrictions among all dimensions"""
        return self({dimname: PL.max_pattern for dimname, PL in self.dimension_languages.items()})

    ######################################
    # Operations with a Pattern Language #
    ######################################
    def fit(self, X: dict[str, TProtoValue]):
        """Set Language parameters according to the data `X`"""
        patterns: list[Pattern] = [self(p) for p in X.values()]
        dimnames = {dimname for p in patterns for dimname in p.value.keys()}

        languages_per_dimension = {dimnames: set() for dimnames in dimnames}
        for p in patterns:
            for dimname, dimpattern in p.value.items():
                 languages_per_dimension[dimname].add(dimpattern.Language)

        dimlangs = dict()
        for dimname, langs in languages_per_dimension.items():
            if len(langs) > 1:
                raise ValueError(f"Values among dimension `{dimname}` belong to multiple pattern languages: {langs}. "
                                 f"Transform the input data `X` so that one dimension would contains just one type of patterns.")
            if len(langs) == 0:
                raise ValueError(f"Unable to identify pattern language for dimension `{dimname}`."
                                 f"Transform the input data `X` so that one dimension would contains just one type of patterns.")
            dimlangs[dimname] = next(iter(langs))

        patterns_per_dimension = {dimname: [] for dimname in dimnames}
        for p in patterns:
            for dimname, dimpattern in p.value.items():
                patterns_per_dimension[dimname].append(dimpattern)
        for dimname, dimlang in dimlangs.items():
            if not dimlang.bounded:
                dimlang.fit(dict(enumerate(patterns_per_dimension[dimname])))

        self.dimension_languages = dimlangs
        return self

    @require_bounds
    def atomic_patterns_generator(self, controlled: bool = False) -> Generator[tuple[Pattern, set[Pattern]], bool, None]:
        for dimname, dimlanguage in self.dimension_languages.items():
            dimgenerator = dimlanguage.atomic_patterns_generator(controlled=controlled)
            if not controlled:
                for atom, subatoms in dimgenerator:
                    yield self.PatternClass({dimname: atom}), {self.PatternClass({dimname: subatom}) for subatom in subatoms}
                continue

            # if controlled
            atom, subatoms = next(dimgenerator)  # initialise the generator
            try:
                while True:
                    to_continue = yield self.PatternClass({dimname: atom}), {self.PatternClass({dimname: subatom}) for subatom in subatoms}
                    atom, subatoms = dimgenerator.send(to_continue)
            except StopIteration:
                continue


    #########################
    # Creation of a Pattern #
    #########################
    def preprocess_value(self, value: TProtoValue) -> TValue:
        """Transform a proto-value into a valid Cartesian pattern value"""
        if self.dimension_languages is not None:
            value_new = dict()
            for k, v in value.items():
                if isinstance(v, self[k].PatternClass):
                    value_new[k] = v
                    continue
                try:
                    value_new[k] = self[k](v)
                except ValueError as e:
                    raise ValueError(f"Error when initialising value {v} for dimension {k}: {e}")
            value = value_new
        else:  # not bounded
            non_pattern_dimensions = {k for k, v in value.items() if not isinstance(v, Pattern)}
            if non_pattern_dimensions:
                raise ValueError(
                    f"Cannot preprocess dimensions {non_pattern_dimensions} with Cartesian language since the dimension languages are unknown and values among said dimensions are not of Pattern class. " 
                    f"Either convert these dimensional descriptions to Pattern classes "
                    f"or define `{self}.dimension_languages` parameters."
                )

        value = dict(value)
        for k in list(value):
            try:
                min_pattern = value[k].Language.min_pattern
            except NotBoundedError:
                continue

            #if min_pattern is not None and value[k] == min_pattern:
            #    del value[k]
        dimensions_order = self.dimensions_order if self.dimensions_order is not None else sorted(value)
        dimensions_order = {dimname: idx for idx, dimname in enumerate(dimensions_order)}
        keys_order = sorted(value, key=lambda dimname: dimensions_order[dimname])
        return frozendict({k: value[k] for k in keys_order})
    
    def _build_pattern_class(self):
        super()._build_pattern_class()
        def getitem_pattern(pattern: Pattern, item: Union[int, str]) -> Pattern:
            if isinstance(item, int):
                item = pattern.Language.dimensions_order[item]
            val = pattern.value[item] if item in pattern.value else pattern.Language[item].min_pattern
            return val
        setattr(self._pattern_class, '__getitem__', getitem_pattern)

        def iter_pattern(pattern: Pattern) -> Iterator[Pattern]:
            return iter(pattern.value.items())
        setattr(self._pattern_class, '__iter__', iter_pattern)


    ##################################
    # Operations on a single Pattern #
    ##################################
    @pattern_property
    def length(self, pattern: Pattern) -> int:
        """Minimal number of atomic patterns required to describe this pattern"""
        return sum(len(dimpattern) for dimpattern in pattern.value.values())

    @pattern_method
    def atomise(self, pattern: Pattern, atoms_configuration: Literal['min', 'max'] = 'min') -> set[Pattern]:
        """Split Cartesian pattern into a set of atomic patterns for each dimension."""
        return {self({dimname: atom}) for dimname, dimpattern in pattern.value.items() for atom in dimpattern.atomise(atoms_configuration)}

    ###################################
    # Operations on multiple Patterns #
    ###################################
    @pattern_method
    def meet(self, *patterns: Pattern) -> Pattern:
        """Find the maximal common Cartesian subpattern, i.e. the product of maximal subpatterns among all common dimensions"""
        if len(patterns) == 0:
            return self.max_pattern

        common_dimensions: set[str] = reduce(set.intersection, map(set, self.values(*patterns)))
        patterns_per_dimensions = {dimname: [value[dimname] for value in self.values(*patterns)] for dimname in common_dimensions}
        meet = {dimname: dimpatterns[0].meet(*dimpatterns[1:]) for dimname, dimpatterns in patterns_per_dimensions.items()}
        return self(meet)

    @pattern_method
    def join(self, *patterns: Pattern) -> Pattern:
        """Find the minimal common Cartesian superpattern, i.e. the product of minimal common supperpatterns among all specified dimensions"""
        if len(patterns) == 0:
            return self.min_pattern

        all_dimensions: set[str] = reduce(set.union, map(set, self.values(*patterns)), set())
        patterns_per_dimensions = {dimname: [value[dimname] for value in self.values(*patterns) if dimname in value] for dimname in all_dimensions}
        join = {dimname: dimpatterns[0].join(*dimpatterns[1:]) for dimname, dimpatterns in patterns_per_dimensions.items()}
        return self(join)

    @pattern_method
    def issubpattern(self, pattern: Pattern, other: Pattern) -> bool:
        """Test is `pattern` is less precise (or equal) than `other`, i.e. if its patterns along each dimension is a subpattern of the respective `other`'s dimeension"""
        if not (set(pattern.value) <= set(other.value)):
            return False

        return all(self[dimname].issubpattern(dimpattern, other.value[dimname]) for dimname, dimpattern in pattern.value.items())

    @pattern_method
    def difference(self, pattern: Pattern, *others: Pattern) -> Pattern:
        """Find dimension patterns of `pattern` differing from `others`"""
        other = self.join(*others)
        if self.issubpattern(other, pattern):
            return pattern

        return self({
            dname: self[dname].difference(dpattern, other.value[dname]) if dname in other.value else dpattern
            for dname, dpattern in pattern.value.items()
        })

    ###################################
    # Printing and Plotting a Pattern #
    ###################################
    def _stringify_value(self, value: TValue) -> str:
        return str({dimname: str(dimpattern) for dimname, dimpattern in value.items()})

    def _repr_value(self, value: TValue) -> str:
        return repr({dimname: repr(dimpattern) for dimname, dimpattern in value.items()})

    def _format_value(self, value: TValue, spec: str) -> str:
        dct = {dimname: f"{dimpattern}" for dimname, dimpattern in value.items()}
        return f"{dct}"

    @pattern_method
    def plot(
            self, pattern: Pattern,
            fig=None, axes: list[plt.Axes] = None, n_dimensions_per_row: int = None,
            subpattern: Pattern = None, superpattern: Pattern = None,
            dimension_params: dict = None, common_params: dict = None,
            dimension_name_place: Literal['xlabel', 'ylabel', 'title', None] = 'title',
            dimension_name_params: dict = None,
            **kwargs
    ) -> None:
        """Visualise the pattern via matplotlib.pyplot"""
        dimension_params = dict() if dimension_params is None else deepcopy(dimension_params)
        common_params = dict() if common_params is None else deepcopy(common_params)
        for dim in pattern.value:
            if dim not in dimension_params:
                dimension_params[dim] = dict()
        for dim in dimension_params:
            for k, v in common_params.items():
                if k not in dimension_params[dim]:
                    dimension_params[dim][k] = v
        dimension_name_params = dict() if dimension_name_params is None else dimension_name_params

        if axes is None:
            fig = plt.gcf() if fig is None else fig
            n_dimensions_per_row = len(pattern.value) if n_dimensions_per_row is None else n_dimensions_per_row
            axes = fig.subplots(math.ceil(len(pattern.value) / n_dimensions_per_row), n_dimensions_per_row)
            if isinstance(axes, plt.Axes):
                axes = [axes]
        if isinstance(axes, np.ndarray):
            axes = axes.flatten()

        for ax in axes[len(pattern.value):]:
            ax.axis('off')

        subpattern = self(subpattern) if subpattern is not None else pattern
        superpattern = self(superpattern) if superpattern is not None else pattern

        for dim, ax in zip(pattern.value, axes):
            pattern.value[dim].plot(ax=ax, superpattern=superpattern.value[dim], subpattern=subpattern.value[dim], **dimension_params[dim])

            if dimension_name_place == 'xlabel':
                ax.set_xlabel(dim, **dimension_name_params)
            if dimension_name_place == 'ylabel':
                ax.set_ylabel(dim, **dimension_name_params)
            if dimension_name_place == 'title':
                ax.set_title(dim, **dimension_name_params)

        if fig: fig.subplots_adjust()
