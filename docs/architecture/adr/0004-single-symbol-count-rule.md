# ADR 0004: One symbol-count rule for both notations

## Status

Accepted.

## Context

The second paper compares the length of textbook notation with the notation of
the generator calculus for 20 problems. A fair comparison needs one counting rule.

## Decision

`tex_len` in `src/problems.py` counts one symbol per LaTeX command, letter,
number, operator or delimiter, and ignores braces, the subscript sign, spacing
and font commands. Both notations of every problem pass through the same
function in `run()`. A `ponytail:` comment records the ceiling: this is a naive
count, and an encoder over a fixed grammar is the upgrade path.

## Consequences

- The length ratio is reproducible and tested (`test_symbol_count_rules`).
- The ratio measures symbols, not the information content of a formula.

## Evidence

- `src/problems.py`: `tex_len`, `run`.
- `tests/test_problems.py::test_symbol_count_rules`.
- `README.md`: "counted by one rule (`tex_len` in `src/problems.py`)".
