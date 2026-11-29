import functools
from typing import Callable


def pattern_method(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    wrapper._is_pattern_method = True
    return wrapper


def pattern_property(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    wrapper._is_pattern_property = True
    return wrapper


class NotBoundedError(ValueError):
    def __init__(self, language: 'PatternLanguage', method_name: "str") -> None:
        msg = (f"Method `{method_name}` requires {language.__class__.__name__}(...) to be bounded. "
               f"You can either bound the language to some data using `fit` function "
               f"or define all language parameters (shown in `get_parameters()`) by hand.")
        super().__init__(msg)


def require_bounds(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(language_self: "PatternLanguage", *args, **kwargs) -> Callable:
        if not language_self.bounded:
            raise NotBoundedError(language_self, func.__name__)
        return func(language_self, *args, **kwargs)
    wrapper._requires_bounds = True
    return wrapper


def identity_when_unbounded(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(language_self: "PatternLanguage", pattern: "Pattern", *args, **kwargs) -> "Pattern":
        if not language_self.bounded:
            return pattern
        return func(language_self, pattern, *args, **kwargs)
    wrapper._identity_when_unbounded = True
    return wrapper
