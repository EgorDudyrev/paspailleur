import math

import pytest
from frozendict import frozendict

from paspailleur.patterns import built_in_patterns as bip
from paspailleur.patterns.languages.cartesian_language import CartesianLanguage
from paspailleur.patterns.languages.decorators import NotBoundedError
from paspailleur.patterns.languages.interval_language import IntervalLanguage, ClosedIntervalLanguage
from paspailleur.patterns.languages.ngramset_language import NgramSetLanguage


def test_ItemSetPattern():
    a = bip.ItemSetPattern([1, 3, 2])
    a2 = bip.ItemSetPattern({1, 2, 3})
    b = bip.ItemSetPattern([1, 2])
    c = bip.ItemSetPattern([1, 2, 6, 2])
    c2 = bip.ItemSetPattern([1, 2, 6])
    z = bip.ItemSetPattern('123')

    assert a == a2
    assert c == c2
    assert b <= a
    assert not (a <= b)

    assert z.value == frozenset({123})

    a = bip.ItemSetPattern(range(1, 5))
    b = bip.ItemSetPattern(range(3, 7))
    meet = bip.ItemSetPattern(range(3, 5))
    join = bip.ItemSetPattern(range(1, 7))
    assert a & b == meet
    assert a | b == join

    try:
        {a, b, meet, join}
    except TypeError as e:
        assert e

    assert {bip.ItemSetPattern({2, 3})}  # test if hashable
    assert {bip.ItemSetPattern([2, 3])}  # test if hashable

    a = bip.ItemSetPattern(range(1, 5))
    assert str(a) == "{1, 2, 3, 4}"

    a = bip.ItemSetPattern({1, 2, 3, 4})
    b = bip.ItemSetPattern({3, 4, 5, 6, 7})
    sub = bip.ItemSetPattern({1, 2})
    assert a - b == sub

    assert a.Language.min_pattern == bip.ItemSetPattern(set())
    with pytest.raises(NotBoundedError):
        #assert b.max_pattern is None
        b.Language.max_pattern

    pattern = bip.ItemSetPattern([1, 2, 3])
    a = bip.ItemSetPattern("[1, 2, 3]")
    assert a == pattern

    a = bip.ItemSetPattern("1,2,3")
    assert a == pattern

    a = bip.ItemSetPattern('abc')
    assert a == bip.ItemSetPattern(['abc'])


def test_IntervalPattern():
    a = bip.IntervalPattern(((1, True), (10, False)))
    a2 = bip.IntervalPattern('[1, 10)')
    assert a.value == ((1, True), (10, False))
    assert a == a2

    a = bip.IntervalPattern('[-inf, ∞)')
    assert a.lower_bound == -math.inf
    assert a.upper_bound == math.inf

    a = bip.IntervalPattern('[1, 10]')
    b = bip.IntervalPattern('[1, 20]')
    assert a & b == b
    assert a | b == a
    assert a >= b
    assert a.issuperpattern(b)
    assert b <= a
    assert b.issubpattern(a)
    assert not a.issubpattern(b)

    a = bip.IntervalPattern('[1, 10)')
    b = bip.IntervalPattern('(1, 10]')
    meet = bip.IntervalPattern('[1, 10]')
    join = bip.IntervalPattern('(1, 10)')
    assert a & b == meet
    assert a | b == join

    c = bip.IntervalPattern('[-20, 1)')
    assert a | c == a.Language.max_pattern
    assert a.Language.max_pattern | a.Language.min_pattern == a.Language.max_pattern
    assert a.Language.max_pattern & a.Language.min_pattern == a.Language.min_pattern
    assert a & a.Language.max_pattern == a
    assert a | a.Language.max_pattern == a.Language.max_pattern

    assert str(a) == '[1.0, 10.0)'

    assert {a, b}  # Test if hashable

    assert a.Language.min_pattern == bip.IntervalPattern('[-inf, +inf]')
    assert a.Language.max_pattern == bip.IntervalPattern('ø')
    assert {a.Language.max_pattern}  # Test if max pattern is hashable

    assert bip.IntervalPattern('125') == bip.IntervalPattern('[125, 125]')
    assert bip.IntervalPattern(125) == bip.IntervalPattern('[125, 125]')

    BoundedIntervalPattern = IntervalLanguage(bound_universe=(0, 10, 50)).PatternClass

    assert BoundedIntervalPattern(15).value == ((10, False), (50, False))
    assert BoundedIntervalPattern('[0, 10]').value == ((0, True), (10, True))
    assert BoundedIntervalPattern('[0, 10]') == BoundedIntervalPattern('[0, 10]')
    assert BoundedIntervalPattern('[0, 30]') == BoundedIntervalPattern('[0, 50)')
    assert BoundedIntervalPattern('ø').value == ((math.inf, True), (-math.inf, True))


def test_ClosedIntervalPattern():
    a = bip.ClosedIntervalPattern((1, 10))
    a2 = bip.ClosedIntervalPattern('[1, 10]')
    assert a == a2

    #with pytest.raises(ValueError):
    a = bip.ClosedIntervalPattern('(10, 25)')
    assert a.value == ((10, True), (25, True))
    bip.ClosedIntervalPattern('(10, 25]')
    bip.ClosedIntervalPattern('[10, 25)')

    a = bip.ClosedIntervalPattern('[-inf, ∞]')
    assert a.lower_bound == -math.inf
    assert a.upper_bound == math.inf

    a = bip.ClosedIntervalPattern('[1, 10]')
    b = bip.ClosedIntervalPattern('[1, 20]')
    assert a & b == b
    assert a | b == a
    assert a >= b
    assert a.issuperpattern(b)
    assert b <= a
    assert b.issubpattern(a)
    assert not a.issubpattern(b)

    c = bip.ClosedIntervalPattern('[-20, 0]')
    assert a | c == a.Language.max_pattern
    assert a.Language.max_pattern | a.Language.min_pattern == a.Language.max_pattern
    assert a.Language.max_pattern & a.Language.min_pattern == a.Language.min_pattern

    assert str(a) == '[1.0, 10.0]'

    assert {a, b}  # Test if hashable

    assert a.Language.min_pattern == bip.ClosedIntervalPattern('[-inf, +inf]')
    assert a.Language.max_pattern == bip.ClosedIntervalPattern('ø')
    assert {a.Language.max_pattern}  # Test if max pattern is hashable

    assert bip.ClosedIntervalPattern('125') == bip.ClosedIntervalPattern([125, 125])
    assert bip.ClosedIntervalPattern(125) == bip.ClosedIntervalPattern([125, 125])


def test_NgramSetPattern():
    a = bip.NgramSetPattern({('hello', 'world')})
    a2 = bip.NgramSetPattern(['hello     world   '])
    assert a.value == {('hello', 'world')}
    assert a == a2

    a = bip.NgramSetPattern(['hello world', 'who is there'])
    b = bip.NgramSetPattern(['hello there'])
    meet = bip.NgramSetPattern(['hello', 'there'])
    join = bip.NgramSetPattern(['hello world', 'who is there', 'hello there'])
    assert a & b == meet
    assert a | b == join
    assert meet <= a
    assert a <= join

    a = bip.NgramSetPattern(['hello world', 'who is there'])
    assert str(a) == "{'who is there', 'hello world'}"

    assert {a, b, meet, join}  # Test if hashable

    assert a.Language.min_pattern == bip.NgramSetPattern([])
    with pytest.raises(NotBoundedError):
        #assert b.max_pattern is None
        b.Language.max_pattern

    atomic_patterns_true = {'hello', 'world', 'hello world',
                            'who', 'is', 'there', 'who is', 'is there', 'who is there'
                            }
    atomic_patterns_true = {bip.NgramSetPattern({ngram}) for ngram in atomic_patterns_true}
    assert a.atomic_patterns == atomic_patterns_true

    # Test Pattern initialisation via a string
    a = bip.NgramSetPattern("{'hello', 'world'}")
    a2 = bip.NgramSetPattern({'hello', 'world'})
    assert a == a2

    a = bip.NgramSetPattern('"hello", "world"')
    a2 = bip.NgramSetPattern({'hello', 'world'})
    assert a == a2

    a = bip.NgramSetPattern("'hello world', 'world !'")
    a2 = bip.NgramSetPattern({('hello', 'world'), ('world', '!')})
    assert a == a2

    a = bip.NgramSetPattern('hello world')
    a2 = bip.NgramSetPattern({('hello', 'world')})
    assert a == a2


def test_CartesianPattern():
    value = frozendict({
        'age': bip.ClosedIntervalPattern([11, 11]),
        'name': bip.NgramSetPattern(["Harry Potter"])
    })
    a = bip.CartesianPattern(value)
    assert a.value == value

    s = str(a)
    #s_true = "{'age': 11.0, 'name': {'Harry Potter'}}"  # the original version of the test
    s_true = '{\'age\': \'11.0\', \'name\': "{\'Harry Potter\'}"}'  # the test after introducing CartesianLanguages
    assert s == s_true

    value = frozendict({
        'age': bip.ClosedIntervalPattern([-math.inf, math.inf]),
        'name': bip.NgramSetPattern(['somebody'])
    })
    a = bip.CartesianPattern(value)
    b = bip.CartesianPattern(frozendict({'name': value['name']}))
    assert a == b

    a = bip.CartesianPattern({'age': bip.ClosedIntervalPattern('[1, 10]'), 'name': bip.NgramSetPattern(['Harry'])})
    b = bip.CartesianPattern({'age': bip.ClosedIntervalPattern('[5, 20]'), 'house': bip.ItemSetPattern(['Gryffindor'])})
    meet_true = bip.CartesianPattern({'age': bip.ClosedIntervalPattern('[1, 20]')})
    meet = a & b
    assert meet == meet_true

    join_true = bip.CartesianPattern({
        'age': bip.ClosedIntervalPattern('[5, 10]'),
        'name': bip.NgramSetPattern(['Harry']), 'house': bip.ItemSetPattern(['Gryffindor'])
    })
    join = a | b
    assert join == join_true

    AgePattern = ClosedIntervalLanguage(bound_universe=(1, 10)).PatternClass
    a = bip.CartesianPattern({'age': AgePattern('[1, 10]'), 'name': bip.NgramSetPattern(['Harry'])})
    atoms_true = {
        bip.CartesianPattern({'age': AgePattern('[1, inf]')}),
        bip.CartesianPattern({'age': AgePattern('[-inf, 10]')}),
        bip.CartesianPattern({'name': bip.NgramSetPattern(['Harry'])})
    }
    atoms = a.atomic_patterns
    assert atoms == atoms_true

    min_ = a.Language.min_pattern
    assert min_.value == frozendict()  # because min_pattern depends on the class and not on the specific value of the pattern

    HPPattern = CartesianLanguage(dimension_languages={'age': ClosedIntervalLanguage(), 'name': NgramSetLanguage()}).PatternClass
    min_true = HPPattern({})
    a = HPPattern({'age': '[1, 10]', 'name': 'Harry'})
    assert a.Language.min_pattern == min_true

    # assert a.max_pattern is None
    with pytest.raises(NotBoundedError):
        a.Language.max_pattern

    x = bip.CartesianPattern({'age': bip.ClosedIntervalPattern('[1, 10]')})

    # max_ = x.max_pattern
    # assert max_ is None  # because max_pattern depends on the class and not on the specific value of the pattern
    with pytest.raises(NotBoundedError):
        a.Language.max_pattern

    x = HPPattern({'age': '[1, 10]'})
    #assert x.max_pattern is None  # because max_pattern for 'name' dimension is not known
    with pytest.raises(NotBoundedError):
        x.Language.max_pattern

    HPPattern2 = CartesianLanguage(dimension_languages={'age': ClosedIntervalLanguage()}).PatternClass
    max_true = HPPattern2({'age': 'ø'})
    assert HPPattern2({'age': 42}).Language.max_pattern == max_true

    x = HPPattern({'age': '[1, 10]'})
    x_list = list(x)
    assert x_list == [('age', AgePattern('[1, 10]'))]
