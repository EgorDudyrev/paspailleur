from paspailleur.patterns.languages.itemset_language import ItemSetLanguage


def test_init():
    PL = ItemSetLanguage()
    assert PL.name == 'ItemSetLanguage'
    assert PL.item_universe is None

    PL = ItemSetLanguage(item_universe=['x', 'y', 'z'])
    assert PL.item_universe == frozenset(['x', 'y', 'z'])
    assert PL.min_pattern.value == frozenset()
    assert PL.max_pattern.value == frozenset(['x', 'y', 'z'])

    assert {PL.min_pattern}  # test if generated patterns are hashable


def test_create_pattern():
    PL = ItemSetLanguage()
    a = PL([1, 3, 2])
    a2 = PL({1, 2, 3})
    assert a == a2

    b = PL([1, 2])
    assert b <= a
    assert not (a <= b)

    c = PL([1, 2, 6, 2])
    c2 = PL([1, 2, 6])
    assert c == c2

    z = PL('123')
    assert z.value == frozenset({123})

    x = PL("{1, 2, 3}")
    assert x.value == frozenset({1, 2, 3})

    x = PL("frozenset({1, 2, 3})")
    assert x.value == frozenset({1, 2, 3})


def test_meet():
    PL = ItemSetLanguage()
    a = PL(range(1, 5))
    b = PL(range(3, 7))
    meet = PL(range(3, 5))
    assert PL.meet(a, b, a, b) == meet
    assert a & b == meet


def test_join():
    PL = ItemSetLanguage()
    a = PL(range(1, 5))
    b = PL(range(3, 7))
    join = PL(range(1, 7))

    assert PL.join(a, b, a, b) == join
    assert a | b == join


def test_atomise():
    PL = ItemSetLanguage()
    a = PL([1, 2, 3])
    atoms = {PL([1]), PL([2]), PL([3])}
    assert PL.atomise(a) == atoms
    assert a.atomise() == atoms


def test_length():
    PL = ItemSetLanguage()
    a = PL([1, 2, 3])
    assert PL.length(a) == 3
    assert len(a) == 3


def test_subtract():
    PL = ItemSetLanguage()
    a = PL([1, 2, 3, 4, 5])
    b = PL([1, 2, 6])
    c = PL([5])
    diff_true = PL([3, 4])
    diff = PL.difference(a, b, c)
    assert diff == diff_true

    assert a - b - c == diff_true

