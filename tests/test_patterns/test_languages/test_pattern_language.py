from functools import reduce

import pytest

from paspailleur.patterns.languages.pattern_language import PatternLanguage
from paspailleur.patterns.languages.decorators import pattern_method


def test_init():
    pl = PatternLanguage()
    assert pl.name == 'PatternLanguage'


def test_create_pattern():
    pl = PatternLanguage()
    setattr(pl, 'preprocess_value', lambda value: frozenset(value))

    p1 = pl.create_pattern([1,2,3])
    p2 = pl.create_pattern({1,2,3})
    p3 = pl.create_pattern('{1,2,3}')
    assert p1.value == frozenset({1, 2, 3})
    assert p2.value == frozenset({1, 2, 3})
    assert p3.value == frozenset({1, 2, 3})
    assert p1 == p2
    assert p1 == p3


def test_pattern_methods():
    PL = PatternLanguage()
    p1, p2 = PL(frozenset({10, 20, 30})), PL(frozenset({10, 20, 30}))
    p3 = PL(frozenset({10, 20}))

    assert 'isequal' in PL.pattern_methods
    assert PL.isequal(p1, p2)
    assert not PL.isequal(p1, p3)
    assert p1.isequal(p2)
    assert not p2.isequal(p3)

    assert 'meet' not in PL.pattern_methods
    with pytest.raises(AttributeError):
        p1.meet(p2)


    class CustomLanguage(PatternLanguage):
        def preprocess_value(self, value):
            return frozenset(value)

        @pattern_method
        def meet(self, *patterns):
            return self(reduce(frozenset.intersection, map(lambda p: p.value, patterns)))

    CPL = CustomLanguage()
    p1, p2 = CPL([10, 20, 30]), CPL({20, 40})
    p3 = CPL([20])

    assert 'meet' in CPL.pattern_methods
    assert CPL.meet(p1, p2) == p3
    assert p1.meet(p2) == p3
    assert p1.meet(p2, p2, p2) == p3
    assert p1 & p2 == p3


def test_pattern_properties():
    PL = PatternLanguage()
    p1 = PL(frozenset({10, 20, 30}))
    assert 'length' in PL.pattern_properties
    with pytest.raises(NotImplementedError):
        len(p1)
    with pytest.raises(NotImplementedError):
        PL.length(p1)
    with pytest.raises(NotImplementedError):
        p1.length

    class CustomLanguage(PatternLanguage):
        def atomise(self, pattern, atoms_configuration):
            return {self(frozenset({v})) for v in pattern.value}

    CPL = CustomLanguage()
    p1 = CPL(frozenset({10, 20, 30}))
    assert CPL.length(p1) == 3
    assert p1.length == 3
    assert len(p1) == 3
    assert len(CPL({2, 3})) == 2

