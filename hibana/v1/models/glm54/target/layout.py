"""Physical ownership and the two passes through the recurrent block."""

BOUNDS = (0, 21, 40, 59, 78)
PREFIX = "model.language_model."
LOOP_START, LOOP_END = 26, 54
EXECUTIONS = tuple(range(54)) + tuple(range(26, 78))
TAPS = (82, 88, 94, 100, 106)
