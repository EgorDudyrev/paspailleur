import pandas as pd

from paspailleur.patterns.languages.cartesian_language import CartesianLanguage
from paspailleur.patterns.languages.categoryset_language import CategorySetLanguage
from paspailleur.patterns.languages.interval_language import IntervalLanguage
from paspailleur.patterns.languages import factories


def test_from_pandas():
    df = pd.DataFrame({'age': {'Alex': 10, 'Bob': 20}, 'country': {'Alex': 'Argentina', 'Bob': 'Belgium'}})

    AgeLanguage = IntervalLanguage(bound_universe=(10, 20), name='ageLanguage')
    CountryLanguage = CategorySetLanguage(category_universe={'Argentina', 'Belgium'}, name='countryLanguage')
    DataLanguage = CartesianLanguage(dimension_languages={'age': AgeLanguage, 'country': CountryLanguage}, dimensions_order=('age', 'country'))

    factored = factories.from_pandas(df)
    assert isinstance(factored, CartesianLanguage)
    assert factored.dimensions_order == ('age', 'country')
    assert isinstance(factored['age'], IntervalLanguage)
    assert isinstance(factored['country'], CategorySetLanguage)
    assert factored['age'].bound_universe == (10, 20)
    assert factored['country'].category_universe == {'Argentina', 'Belgium'}
    assert factored['age'].get_params() == DataLanguage['age'].get_params()
    assert factored['country'].get_params() == DataLanguage['country'].get_params()
