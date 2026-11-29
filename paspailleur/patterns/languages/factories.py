import textwrap
import warnings

import numpy as np
import pandas as pd

from paspailleur.patterns.languages.cartesian_language import CartesianLanguage
from paspailleur.patterns.languages.categoryset_language import CategorySetLanguage
from paspailleur.patterns.languages.interval_language import IntervalLanguage
from paspailleur.patterns.languages.pattern_language import PatternLanguage


def from_pandas(df: pd.DataFrame) -> CartesianLanguage:
    dimension_types: dict[str, PatternLanguage] = {}
    for f, dtype in df.dtypes.items():
        if not isinstance(f, str):
            warnings.warn(
                f"Column name '{f}' is not a string. It will be automatically converted to a string."
            )
        if np.issubdtype(dtype, np.number):
            language = IntervalLanguage(name=f"{f}Language")
        elif np.issubdtype(dtype, np.object_):
            language = CategorySetLanguage(name=f"{f}Language")
        dimension_types[str(f)] = language
    language = CartesianLanguage(dimension_languages=dimension_types, dimensions_order=df.columns)
    language.fit(df.to_dict('index'))
    assert language.bounded
    assert all(dim.bounded for dim in language.dimension_languages.values())

    for f in df.columns:
        if df[f].isna().any():
            warnings.warn(
                f"Dimension '{f}' has `nan` values. "
                f"If unchanged, they will be map to the minimal pattern per dimension: " +
                textwrap.shorten(str(language[f].min_pattern), 40)
            )
    return language
