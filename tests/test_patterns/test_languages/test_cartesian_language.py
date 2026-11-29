import pytest
from frozendict import frozendict

from paspailleur.patterns.languages.cartesian_language import CartesianLanguage
from paspailleur.patterns.languages.decorators import NotBoundedError
from paspailleur.patterns.languages.interval_language import IntervalLanguage
from paspailleur.patterns.languages.itemset_language import ItemSetLanguage
from paspailleur.patterns.languages.ngramset_language import NgramSetLanguage


def test_init():
    PL = CartesianLanguage()
    assert PL.name == 'CartesianLanguage'
    assert PL.dimensions_order is None
    assert PL.dimension_languages is None


def test_dimensions_order():
    PL = CartesianLanguage()
    assert PL.dimensions_order is None

    PL = CartesianLanguage(dimensions_order=['x1', 'x2', 'x3'])
    assert PL.dimensions_order == ('x1', 'x2', 'x3')


def test_dimension_languages():
    PL = CartesianLanguage()
    assert PL.dimension_languages is None

    dimlangs = frozendict({'x1': IntervalLanguage(), 'x2': NgramSetLanguage(), 'x3': ItemSetLanguage()})
    PL = CartesianLanguage(dimension_languages=dimlangs)
    assert PL.dimension_languages == dimlangs
    assert PL.dimensions_order == ('x1', 'x2', 'x3')


def test_min_pattern():
    PL = CartesianLanguage()
    assert PL.min_pattern.value == frozendict()


def test_max_pattern():
    PL = CartesianLanguage()
    with pytest.raises(NotBoundedError):
        PL.max_pattern

    PL = CartesianLanguage(dimension_languages={'x1': IntervalLanguage(), 'x2': ItemSetLanguage()})
    with pytest.raises(NotBoundedError):
        PL.max_pattern

    PL = CartesianLanguage(dimension_languages={'x1': IntervalLanguage(), 'x2': ItemSetLanguage(item_universe=['a','b','c'])})
    assert PL.max_pattern.value == frozendict({'x1': IntervalLanguage().max_pattern, 'x2': ItemSetLanguage()({'a', 'b', 'c'})})


def test_fit():
    DTypes = {'x1': IntervalLanguage(), 'x2': ItemSetLanguage()}
    data = {
        'g1': {'x1': DTypes['x1'](42), 'x2': DTypes['x2']({'a'})},
        'g2': {'x1': DTypes['x1'](24)},
        'g3': {'x2': DTypes['x2']({'b'})},
        'g4': dict()
    }
    PL = CartesianLanguage()
    PL.fit(data)
    assert set(PL.dimensions_order) == {'x1', 'x2'}
    assert isinstance(PL.dimension_languages['x1'], IntervalLanguage)
    assert isinstance(PL.dimension_languages['x2'], ItemSetLanguage)
    assert PL.dimension_languages['x1'].bound_universe == (24, 42)
    assert PL.dimension_languages['x2'].item_universe == frozenset({'a', 'b'})


    DTypes = {'x1': IntervalLanguage(), 'x2': ItemSetLanguage()}
    data = {
        'g1': {'x1': 42, 'x2': {'a'}},
        'g2': {'x1': 24},
        'g3': {'x2': {'b'}},
        'g4': dict()
    }
    PL = CartesianLanguage(dimension_languages=DTypes)
    PL.fit(data)
    assert PL.dimensions_order == ('x1', 'x2')
    assert isinstance(PL.dimension_languages['x1'], IntervalLanguage)
    assert isinstance(PL.dimension_languages['x2'], ItemSetLanguage)
    assert PL.dimension_languages['x1'].bound_universe == (24, 42)
    assert PL.dimension_languages['x2'].item_universe == frozenset({'a', 'b'})


def test_preprocess_value():
    DLangs = {'age': IntervalLanguage(), 'name': NgramSetLanguage(), 'house': ItemSetLanguage()}

    PL = CartesianLanguage()
    val = {'age': DLangs['age'](42), 'name': DLangs['name']('Harry')}
    assert PL.preprocess_value(val) == frozendict(val)
    with pytest.raises(ValueError):
        PL.preprocess_value({'age': 42, 'name': 'Harry'})

    PL = CartesianLanguage(dimension_languages=DLangs)
    assert PL.preprocess_value({'age': 42, 'name': 'Harry'}) == frozendict(val)


def test_length():
    DLangs = {'age': IntervalLanguage(), 'name': NgramSetLanguage(), 'house': ItemSetLanguage()}
    val = {'age': DLangs['age'](42), 'name': DLangs['name']('Harry')}

    PL = CartesianLanguage()
    p = PL(val)
    assert PL.length(p) == 3

    assert PL.length(PL.min_pattern) == 0


def test_atomise():
    DLangs = {'age': IntervalLanguage(), 'name': NgramSetLanguage(), 'house': ItemSetLanguage()}
    val = {'age': DLangs['age'](42), 'name': DLangs['name']('Harry')}

    PL = CartesianLanguage(dimension_languages=DLangs)
    p = PL(val)
    atoms_true = {PL({'age': '>= 42'}), PL({'age': '<= 42'}), PL({'name': 'Harry'})}
    atoms =  PL.atomise(p, 'min')
    assert atoms == atoms_true


def test_meet():
    PL = CartesianLanguage(dimension_languages={'age': IntervalLanguage(), 'name': NgramSetLanguage(), 'house': ItemSetLanguage()})
    a = PL({'age': '[1, 10]', 'name': 'Harry'})
    b = PL({'age': '[5, 20]', 'house': 'Gryffindor'})
    meet_true = PL({'age': '[1, 20]'})
    meet = PL.meet(a, b)
    assert meet == meet_true
    assert a & b == meet_true

def test_join():
    PL = CartesianLanguage(dimension_languages={'age': IntervalLanguage(), 'name': NgramSetLanguage(), 'house': ItemSetLanguage()})
    a = PL({'age': '[1, 10]', 'name': 'Harry'})
    b = PL({'age': '[5, 20]', 'house': 'Gryffindor'})

    join_true = PL({'age': '[5, 10]', 'name': 'Harry', 'house': 'Gryffindor'})
    join = a | b
    assert join == join_true


def test_issubpattern():
    DLangs = {'age': IntervalLanguage(), 'name': NgramSetLanguage(), 'house': ItemSetLanguage()}
    PL = CartesianLanguage(dimension_languages=DLangs)
    a = PL({'age': '[1, 10]', 'name': 'Harry'})
    b = PL({'age': '[5, 20]', 'house': 'Gryffindor'})
    assert PL.issubpattern(PL.min_pattern, a)
    assert PL.issubpattern(PL.min_pattern, b)
    assert not PL.issubpattern(a, b)

    c = PL({'age': '[0, 100]', 'name': 'Harry'})
    assert PL.issubpattern(c, a)
    assert PL.issuperpattern(a, c)
    assert PL.issubpattern_proper(c, a)
    assert PL.issuperpattern_proper(a, c)

    d = PL({'age': '[1, 10]', 'name': 'Harry'})
    e = PL({'age': '[1, 10]', 'house': 'Gryffindor'})
    assert not PL.issubpattern(d, e)



def test_difference():
    DLangs = {'age': IntervalLanguage(), 'name': NgramSetLanguage(), 'house': ItemSetLanguage()}
    PL = CartesianLanguage(dimension_languages=DLangs)
    a = PL({'age': '[5, 10]', 'name': 'Harry'})
    b = PL({'age': '[1, 10]', 'house': 'Gryffindor'})
    diff_true = PL({'age': '>= 5', 'name': 'Harry'})
    diff = PL.difference(a, b)
    assert diff == diff_true

    d = PL({'age': '[5, 9]', 'name': 'Harry'})
    assert PL.difference(d, a) == d

