# ADR 0003: Synergy operator kept as a measured negative result

## Status

Accepted.

## Context

A proposed "open system" operator adds a term `2√(s·(g(a)+g(b)))` to the sum in
the chart. For `s > 0` it is commutative but not associative and has no neutral
element, so it is not an arithmetic.

## Decision

`SynergyArithmetic` stays in `src/fga.py` so that the failure can be measured
rather than asserted. `verify.py` measures the associativity and identity
defects and writes them to `results.json` and `paper/data/synergy_assoc.dat`.
`sub` raises `NotImplementedError`, because subtraction is not the inverse of
addition for `s > 0`. The operator has a descriptive name in the papers.

## Consequences

- The papers can report concrete defects (README: associativity violated by
  `4.8 · 10⁻²`, neutral element by `1.14` at `s = 0.5`).
- A test guards the negative result.
- The class inherits methods of `Arithmetic` such as `mul` that call `g` and
  `g_inv`, which `SynergyArithmetic` does not define.

## Evidence

- `src/fga.py`: class `SynergyArithmetic` and its docstring.
- `scripts/verify.py`: `run_synergy()`.
- `tests/test_axioms.py::test_synergy_is_not_an_arithmetic`.
- Commit `2a9394c` ("Name the synergy operator descriptively").
