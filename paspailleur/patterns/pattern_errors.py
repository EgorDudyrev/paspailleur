class ImpossiblePatternError(ValueError):
    pass


class ObsoletePatternError(Exception):
    def __init__(self, pattern_description: str):
        message = (f"Pattern {pattern_description} is obsolete:" +
                    "the parameters of pattern's language were updated and no longer support the given pattern."
                   "Please re-initialise the pattern using the updated pattern language")
        super().__init__(message)
