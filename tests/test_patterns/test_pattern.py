import operator
from functools import reduce

import pytest

from paspailleur.patterns.languages.decorators import pattern_method
from paspailleur.patterns.languages.pattern_language import PatternLanguage
from paspailleur.patterns.pattern import Pattern
from bitarray import frozenbitarray as fbarray


def test_init():
    with pytest.raises(ValueError):
        Pattern(42)

    PClass = PatternLanguage().PatternClass
    a = PClass(frozenset({1, 2, 3}))
    assert a.value == frozenset({1, 2, 3})
    assert {a}


def test_eq():
    Pattern = PatternLanguage().PatternClass

    a = Pattern(frozenset({1,2,3}))
    b = Pattern(frozenset({1,2,3}))
    c = Pattern(frozenset({3}))

    assert a == a
    assert a == b
    assert not (a != b)
    assert a != c

    a = Pattern(fbarray('111'))
    b = Pattern(fbarray('111'))
    c = Pattern(fbarray('001'))

    assert a == a
    assert a == b
    assert not (a != b)
    assert a != c


def test_and():
    class Language(PatternLanguage):
        @pattern_method
        def meet(self, *patterns):
            return self(reduce(operator.and_, self.values(*patterns)))
    Pattern = Language().PatternClass


    a = Pattern(frozenset({1, 2, 3}))
    b = Pattern(frozenset({0, 2, 3}))
    meet = Pattern(frozenset({2, 3}))
    assert a & b == meet

    a = Pattern(fbarray('10011'))
    b = Pattern(fbarray('01011'))
    meet = Pattern(fbarray('00011'))
    assert a & b == meet


def test_or():
    class Language(PatternLanguage):
        @pattern_method
        def join(self, *patterns):
            return self(reduce(operator.or_, self.values(*patterns)))
    Pattern = Language().PatternClass

    a = Pattern(frozenset({1, 2, 3}))
    b = Pattern(frozenset({0, 2, 3}))
    join = Pattern(frozenset({0, 1, 2, 3}))
    assert a | b == join

    a = Pattern(fbarray('10011'))
    b = Pattern(fbarray('01011'))
    join = Pattern(fbarray('11011'))
    assert a | b == join


def test_substraction():
    class Language(PatternLanguage):
        @pattern_method
        def difference(self, *patterns):
            return self(reduce(operator.sub, self.values(*patterns)))
    Pattern = Language().PatternClass
    a = Pattern(frozenset({1, 2, 3}))
    b = Pattern(frozenset({0, 2, 3}))
    sub = Pattern(frozenset({1}))
    assert a - b == sub


def test_comparisons():
    class Language(PatternLanguage):
        @pattern_method
        def issubpattern(self, pattern, other):
            return pattern.value <= other.value
    Pattern = Language().PatternClass

    a = Pattern(frozenset({1, 2, 3}))
    b = Pattern(frozenset({0, 2, 3}))
    c = Pattern(frozenset({2, 3}))
    d = Pattern(frozenset({2, 3}))
    e = Pattern(frozenset({10, 11}))

    assert not (a <= b)
    assert not a.issubpattern(b)
    assert not (b >= a)
    assert not b.issuperpattern(a)

    assert not (a <= c)
    assert not a.issubpattern(c)
    assert c <= a
    assert c.issubpattern(a)
    assert a.issuperpattern(c)
    assert c <= c
    assert c.issubpattern(c)
    assert c.issuperpattern(c)
    assert not c.issuperpattern(e)

    assert c < a
    assert c == d
    assert b > c
    assert not (b > b)


def test_repr():
    Pattern = PatternLanguage().PatternClass

    a = Pattern(frozenset({1, 2, 3}))
    assert str(a) == "frozenset({1, 2, 3})"

    a = Pattern(fbarray('10011'))
    assert str(a) == "frozenbitarray('10011')"
