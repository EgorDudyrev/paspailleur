import pytest

from paspailleur.patterns.languages.categoryset_language import CategorySetLanguage
from paspailleur.patterns.languages.pattern_language import NotBoundedError


def test_init():
    PL = CategorySetLanguage()
    assert PL.name == 'CategorySetLanguage'
    assert PL.category_universe is None

    PL = CategorySetLanguage(category_universe=['x', 'y', 'z'])
    assert PL.category_universe == frozenset(['x', 'y', 'z'])
    assert PL.min_pattern.value == frozenset(['x', 'y', 'z'])
    assert PL.max_pattern.value == frozenset()

    assert {PL.min_pattern}  # test if generated patterns are hashable


def test_create_pattern():
    PL = CategorySetLanguage()
    a = PL([1, 3, 2])
    a2 = PL({1, 2, 3})
    assert a == a2

    b = PL([1, 2])
    assert a <= b
    assert not (b <= a)

    c = PL([1, 2, 6, 2])
    c2 = PL([1, 2, 6])
    assert c == c2

    z = PL('123')
    assert z.value == frozenset({123})


def test_meet():
    PL = CategorySetLanguage()
    a = PL(range(1, 5))
    b = PL(range(3, 7))
    meet = PL(range(1, 7))
    assert PL.meet(a, b, a, b) == meet
    assert a & b == meet


def test_join():
    PL = CategorySetLanguage()
    a = PL(range(1, 5))
    b = PL(range(3, 7))
    join = PL(range(3, 5))

    assert PL.join(a, b, a, b) == join
    assert a | b == join


def test_atomise():
    PL = CategorySetLanguage()
    a = PL([1, 2])
    with pytest.raises(NotBoundedError):
        PL.atomise(a)

    PL.category_universe = frozenset(range(1, 5))
    atoms = {PL([1, 2, 3]), PL([1, 2, 4])}
    assert PL.atomise(a) == atoms
    assert a.atomise() == atoms



def test_length():
    PL = CategorySetLanguage()
    a = PL([1, 2, 3])
    with pytest.raises(NotBoundedError):
        PL.length(a)

    PL.category_universe = frozenset(range(1, 5))
    assert PL.length(a) == 1  # len(range(1,5))-len(a.value)
    assert len(a) == 1


def test_difference():
    PL = CategorySetLanguage()
    a = PL(['a'])
    assert PL.difference(a, 42) == a  # no category universe is defined, so we expect to get the pattern itself for  expect None for any input

    PL.category_universe = frozenset('abcde')
    ab = PL(['a', 'b'])
    ac = PL(['a', 'c'])
    acde = PL(['a', 'c', 'd', 'e'])
    abde = PL(['a', 'b', 'd', 'e'])

    assert PL.difference(ab, a) == PL.min_pattern
    assert ab - a == PL.min_pattern

    assert PL.difference(a, ab) == acde
    assert a - ab == acde

    assert PL.difference(ab, ac) == abde
    assert ab - ac == abde

