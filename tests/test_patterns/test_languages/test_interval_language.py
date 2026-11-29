import math
import pytest

from paspailleur.patterns.languages.decorators import NotBoundedError
from paspailleur.patterns.languages.interval_language import IntervalLanguage, ClosedIntervalLanguage
from paspailleur.patterns.pattern_errors import ObsoletePatternError


def test_init():
    PL = IntervalLanguage()
    assert PL.name == 'IntervalLanguage'
    assert PL.bound_universe is None
    assert PL.allow_open_bounds

    PL = IntervalLanguage(bound_universe=(10, 20, 30), name='CustomName', allow_open_bounds=False)
    assert PL.bound_universe == (10, 20, 30)
    assert PL.name == 'CustomName'
    assert not PL.allow_open_bounds


def test_bound_universe():
    PL = IntervalLanguage()
    assert PL.bound_universe is None

    with pytest.raises(ValueError):
        PL.bound_universe = ['x', 'y', 'z']

    PL = IntervalLanguage(bound_universe=[30, 20, 10])
    assert PL.bound_universe == (10, 20, 30)

    a = PL((10, 20))
    PL.bound_universe = (0, 100)
    with pytest.raises(ObsoletePatternError):
        a & a



def test_min_pattern():
    PL = IntervalLanguage()
    assert PL.min_pattern.value == ((-math.inf, True), (math.inf, True))
    PL.bound_universe = (10, 20, 30)
    assert PL.min_pattern.value == ((-math.inf, True), (math.inf, True))

    assert {PL.min_pattern}  # test if hashable


def test_max_pattern():
    PL = IntervalLanguage()
    assert PL._controversy_placeholder == ((math.inf, True), (-math.inf, True))
    assert PL.max_pattern.value == PL._controversy_placeholder

    assert {PL.max_pattern}  # test if hashable


def test_create_pattern():
    PL = IntervalLanguage()
    a = PL(1)
    assert a.value == ((1, True), (1, True))

    a = PL(((1, True), (10, False)))
    a2 = PL('[1, 10)')
    assert a.value == ((1, True), (10, False))
    assert a == a2

    a = PL('[-inf, ∞)')
    assert PL.lower_bound(a) == -math.inf
    assert PL.upper_bound(a) == math.inf

    a = PL((10, 20))
    assert a.value == ((10, True), (20, True))

    PL.bound_universe = (10, 20, 30)
    a = PL(15)
    assert a.value == ((10, False), (20, False))

    PL.allow_open_bounds = False
    a = PL(15)
    assert a.value == ((10, True), (20, True))


def test_meet():
    PL = IntervalLanguage()
    assert PL.max_pattern & PL.min_pattern == PL.min_pattern

    a = PL('[1, 10]')
    b = PL('[1, 20]')
    assert a & b == b

    a = PL('[1, 10)')
    b = PL('(1, 10]')
    meet = PL('[1, 10]')
    assert a & b == meet

    meet_fact = a & PL.max_pattern
    assert meet_fact == a


def test_join():
    PL = IntervalLanguage()
    join_fact = PL.min_pattern | PL.max_pattern
    assert join_fact == PL.max_pattern

    a = PL('[1, 10]')
    b = PL('[1, 20]')
    assert a | b == a

    a = PL('[1, 10)')
    b = PL('(1, 10]')
    join = PL('(1, 10)')
    assert a | b == join

    c = PL('[-20, 1)')
    assert a | c == PL.max_pattern


def test_atomise():
    PL = IntervalLanguage()
    a = PL('[1, 10)')
    atoms_min = {PL('>=1'), PL('<10')}
    assert PL.atomise(a, 'min') == atoms_min
    with pytest.raises(NotBoundedError):
        PL.atomise(a, 'max')

    PL.bound_universe = (0, 1, 10, 20)
    atoms_max = {PL('>=0'), PL('>0'), PL('>=1'), PL('<10'), PL('<=10'), PL('<20'), PL('<=20')}
    assert PL.atomise(a, 'min') == atoms_min
    assert PL.atomise(a, 'max') == atoms_max

    PL.allow_open_bounds = False
    a = PL('[1, 10]')
    atoms_max = {PL('>=0'), PL('>=1'), PL('<=10'), PL('<=20')}
    assert PL.atomise(a, 'max') == atoms_max


def test_length():
    PL = IntervalLanguage()
    a = PL('[1, 10]')
    assert PL.length(a) == 2

    a = PL('>=1')
    assert PL.length(a) == 1

    a = PL('<10')
    assert PL.length(a) == 1

    assert PL.length(PL.min_pattern) == 0
    assert PL.length(PL.max_pattern) == 2


def test_difference():
    PL = IntervalLanguage()
    a = PL('[1, 2]')
    b = PL('[1, 3]')
    diff = PL('<=2')
    assert a - b == diff

    assert a - a == PL.min_pattern
    assert b - a == b

    c = PL('[1.2, 1.3]')
    assert c - a == c



def test_closed_interval_language():
    PL = ClosedIntervalLanguage()
    a = PL('(1, 10)')
    assert a.value == ((1, True), (10, True))

    with pytest.raises(ValueError):
        PL.allow_open_bounds = True
