"""Helper module that contains some functions to parse string descriptions into ProtoValues for Patterns"""
import math
from ast import literal_eval
from collections.abc import Iterable
from typing import Any


def parse_string_of_constants(description: str, separator: str = ',') -> set[Any]:
    parsed_value = None

    try:
        parsed_value = literal_eval(description)
    except Exception as e:
        pass

    if parsed_value is not None and isinstance(parsed_value, Iterable):
        return set(parsed_value)

    if is_bounded := description.startswith(('(', '[', '{')) and description.endswith((')', ']', '}')):
        description = description[1:-1]
    value_iterator = description.split(separator)
    parsed_value = []
    for v in value_iterator:
        try:
            new_v = literal_eval(v)
        except:
            new_v = v
        parsed_value.append(new_v)

    if parsed_value is None:
        raise ValueError(f'Could not parse "{description}" as a string of constants')

    return set(parsed_value)


def parse_interval_description(
        value: str,
        emptyset_placeholder = ((math.inf, True), (-math.inf, True))
) -> tuple[tuple[float, bool], tuple[float, bool]]:
    """
    Parse a string description into an interval pattern value.

    Parameters
    ----------
    value: str
        The string description of the interval pattern.
    emptyset_placeholder: Default ((math.inf, True), (-math.inf, True))
        The value to use when face the empty interval.
        As there is infinite amount of ways how to represent empty interval using a pair of lower and upper bounds

    Returns
    -------
    parsed: tuple[lower_bound, upper_bound] where every bound is a pair (value, is_closed)
        The parsed interval pattern value.

    Examples
    --------
    >>> parse_interval_description('[1, 5)')
    ((1.0, True), (5.0, False))
    """
    value = value.strip()
    if value == 'ø':
        return emptyset_placeholder

    if value.startswith('>'):
        if value.startswith('>='):
            return (literal_eval(value[2:]), True), (math.inf, True)
        return (literal_eval(value[1:]), False), (math.inf, True)

    if value.startswith('<'):
        if value.startswith('<='):
            return (-math.inf, True), (literal_eval(value[2:]), True)
        return (-math.inf, True), (literal_eval(value[1:]), False)

    if ',' not in value:
        try:
            return (float(value), True), (float(value), True)
        except Exception as e:
            pass

    lb, ub = map(str.strip, value[1:-1].replace('∞', 'inf').split(','))
    closed_lb, closed_ub = value[0] == '[', value[-1] == ']'
    return (float(lb), bool(closed_lb)), (float(ub), bool(closed_ub))
