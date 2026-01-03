"""Helper module that contains some functions to parse string descriptions into ProtoValues for Patterns"""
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

