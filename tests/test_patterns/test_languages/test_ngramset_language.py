import pytest

from paspailleur.patterns.languages.decorators import NotBoundedError
from paspailleur.patterns.languages.ngramset_language import NgramSetLanguage
from paspailleur.patterns.pattern_errors import ImpossiblePatternError
from paspailleur.patterns.pattern_errors import ObsoletePatternError


def test_init():
    PL = NgramSetLanguage()
    assert PL.name == 'NgramSetLanguage'
    assert PL.words_universe is None
    assert PL.maximal_ngrams is None
    assert PL.separator == ' '
    assert PL.stopwords == frozenset()


    PL = NgramSetLanguage(words_universe=['hello', 'world', '!'], maximal_ngrams=[('hello', 'world', '!')], stopwords=['!'], name='Custom')
    assert PL.name == 'Custom'
    assert PL.words_universe == frozenset(['hello', 'world', '!'])
    assert PL.maximal_ngrams == frozenset({('hello', 'world', '!')})
    assert PL.stopwords == frozenset({'!'})


def test_words_universe():
    PL = NgramSetLanguage()
    assert PL.words_universe is None

    with pytest.raises(ValueError):
        PL.words_universe = ['hello', 'world', 42]

    PL.words_universe = ['!', 'world', 'hello']
    assert PL.words_universe == frozenset(['hello', 'world', '!'])

    a = PL({('hello', 'world', '!')})
    PL.words_universe = ['hello', 'world']
    with pytest.raises(ObsoletePatternError):
        a & a

    with pytest.raises(ImpossiblePatternError):
        PL({('hello', 'world', '!')})


def test_stopwords():
    PL = NgramSetLanguage()
    assert PL.stopwords == frozenset()

    PL.stopwords = ['!']
    p = PL({('hello', 'world', '!')})
    assert p.value == frozenset({('hello', 'world', '!')})
    q = PL({('!', '!', '!')})
    assert q == PL.min_pattern


def test_maximal_ngrams():
    PL = NgramSetLanguage()
    assert PL.maximal_ngrams is None

    PL.maximal_ngrams = {('hello', 'hello'), ('world', 'world')}
    assert PL.maximal_ngrams == frozenset({('hello', 'hello'), ('world', 'world')})
    with pytest.raises(ImpossiblePatternError):
        PL({'hello hello world'})


def test_min_pattern():
    PL = NgramSetLanguage()
    assert PL.min_pattern.value == frozenset()

    assert {PL.min_pattern}


def test_max_pattern():
    PL = NgramSetLanguage()
    with pytest.raises(NotBoundedError):
        PL.max_pattern

    PL.maximal_ngrams = {('hello', 'hello'), ('world', 'world')}
    assert PL.max_pattern.value == frozenset({('hello', 'hello'), ('world', 'world')})
    with pytest.raises(ImpossiblePatternError):
        PL({'hello hello world'})


def test_create_pattern():
    PL = NgramSetLanguage()
    a = PL({('hello', 'world')})
    a2 = PL(['hello      world    '])
    assert a.value == {('hello', 'world')}
    assert a == a2

    a = PL("{'hello', 'world'}")
    a2 = PL({'hello', 'world'})
    assert a == a2

    a = PL('"hello", "world"')
    a2 = PL({'hello', 'world'})
    assert a == a2

    a = PL("'hello world', 'world !'")
    a2 = PL({('hello', 'world'), ('world', '!')})
    assert a == a2

    a = PL('hello world')
    a2 = PL({('hello', 'world')})
    assert a == a2


def test_meet():
    PL = NgramSetLanguage()
    a = PL(['hello world', 'who is there'])
    b = PL(['hello there'])
    meet = PL(['hello', 'there'])
    meet_fact = PL.meet(a, b)
    assert meet_fact == meet
    assert a & b == meet


def test_join():
    PL = NgramSetLanguage()
    a = PL(['hello world', 'who is there'])
    b = PL(['hello there'])
    join = PL(['hello world', 'who is there', 'hello there'])
    assert PL.join(a, b) == join
    assert a | b == join


def test_atomise():
    PL = NgramSetLanguage()

    a = PL(['hello world', 'who is there'])
    atomic_patterns_true = {
        'hello', 'world', 'hello world',
        'who', 'is', 'there', 'who is', 'is there', 'who is there'
    }
    atomic_patterns_true = {PL({ngram}) for ngram in atomic_patterns_true}
    assert PL.atomise(a, 'max') == atomic_patterns_true

def test_length():
    PL = NgramSetLanguage()
    a = PL(['hello world', 'who is there'])
    assert PL.length(a) == 2

    a = PL({('hello', 'world', '!')})
    assert PL.length(a) == 1


def test_difference():
    PL = NgramSetLanguage()
    a = PL(['hello world', 'who is there'])
    b = PL(['hello there'])
    c = PL(['hello world'])
    d = PL(['who is there'])

    assert PL.difference(a, b) == a
    assert PL.difference(a, a) == PL.min_pattern
    assert PL.difference(a, c) == d
    assert PL.difference(d, a) == PL.min_pattern
