# ADR 0002: Lambert inverse solved in the log domain

## Status

Accepted.

## Context

The closed form `g⁻¹(y) = W(eʸ)` of the Lambert generator `g(x) = x + ln x`
overflows in double precision for `y > 709.78`, which is the range where the
arithmetic approaches ordinary addition.

## Decision

`LambertArithmetic.g_inv` solves `x + ln x = y` with `solve_monotone`, a Newton
iteration with step halving that keeps the iterate finite. For `y < −700` it
returns `0.0`, because the true root underflows. `lambert_w(z)` solves
`w + ln w = ln z` for the same reason. Generators without a closed-form inverse
(Kepler) use the same solver.

## Consequences

- The inverse works for large `y`; the README states "up to `y = 10⁶` and beyond".
- Each call runs a Python loop per element, slower than closed-form inverses.
- No dependency on `scipy`.

## Evidence

- `src/fga.py`: module docstring, `solve_monotone`, `lambert_w`, `LambertArithmetic.g_inv`.
- `tests/test_axioms.py::test_lambert_inverse_survives_large_arguments`.
