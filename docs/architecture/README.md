# Architecture: function-generated arithmetics

This document describes how the repository is built, following the arc42
template. The project README ([../../README.md](../../README.md)) describes the
mathematics and the results.

## 1. Introduction and goals

The repository is a reproducible research package for operations of the form
`a ⊕ b = g⁻¹(g(a) + g(b))`. It contains:

- a reference implementation of 10 generators and 1 non-associative variant (`src/fga.py`);
- an extension with units, jets and a temperature-scaled sum (`src/gcalc.py`);
- 20 physics problems, each written in two notations and evaluated along two routes (`src/problems.py`);
- scripts that compute every number and figure used by the papers (`scripts/verify.py`, `scripts/figures.py`);
- three LaTeX papers with committed PDFs (`paper/`).

Quality goals, in priority order:

| Priority | Goal | How the repository meets it |
|---|---|---|
| 1 | Reproducibility | Every number in the papers comes from a script; outputs are machine-readable (`results.json`, `results_problems.json`). |
| 2 | Correctness of stated laws | Laws are checked by `scripts/verify.py` and again by `pytest`. |
| 3 | Minimal dependencies for the checks | `src/fga.py` and `src/gcalc.py` need only `numpy`. |

## 2. Constraints

| Constraint | Source |
|---|---|
| Python; CI uses Python 3.12 | `.github/workflows/ci.yml`, `.gitlab-ci.yml` |
| Dependencies: `numpy>=1.24`, `pytest>=7.0`, `matplotlib>=3.8`, `seaborn>=0.13` | `requirements.txt` |
| Checks need only `numpy`; figures need `matplotlib` and `seaborn` | `README.md`, section "Reproduce" |
| Papers need TeX Live with `pgfplots`, `babel-polish`, `csquotes`, `icomma`, `placeins` | `README.md`, section "Reproduce" |
| Licence: MIT | `LICENSE`, `CITATION.cff` |
| No installable package: modules are imported from the repository root | `sys.path.insert` in `scripts/*.py` and `tests/*.py` |

## 3. Context and scope

```mermaid
%%{init: {"flowchart": {"curve": "stepAfter"}, "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif"}}}%%
flowchart LR
    RES["Researcher or reader"] -->|"make all"| REPO["Repository scripts and modules"]
    RES -->|"reads"| PDF["paper/*.pdf"]
    REPO -->|"numeric core"| NUMPY["numpy"]
    REPO -->|"figures and GIFs"| MPL["matplotlib, seaborn, Pillow writer"]
    REPO -->|"writes"| DATA["results.json, results_problems.json, paper/data/*"]
    DATA -->|"input"| TEX["pdflatex (TeX Live)"]
    TEX -->|"builds"| PDF
    GH["GitHub Actions"] -->|"jobs verify and paper"| REPO
    GL["GitLab CI"] -->|"stages verify and paper"| REPO
```

Out of scope: a command-line calculator, an installable Python package, and a
web interface. No file in the repository provides them.

## 4. Solution strategy

- **One base class, generators as subclasses.** `Arithmetic` in `src/fga.py`
  implements the induced operations from `g` and `g_inv`.
- **Generated, not typed.** Scripts write every table, data file and figure; the
  papers read them. See [ADR 0001](adr/0001-all-numbers-generated-by-scripts.md).
- **Log-domain inverse for Lambert.** See [ADR 0002](adr/0002-log-domain-lambert-inverse.md).
- **Negative result kept in code.** The synergy operator is implemented so its
  failure can be measured. See [ADR 0003](adr/0003-synergy-operator-as-measured-negative-result.md).
- **One symbol-count rule for both notations.** See [ADR 0004](adr/0004-single-symbol-count-rule.md).

## 5. Building block view

```mermaid
%%{init: {"flowchart": {"curve": "stepAfter"}, "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif"}}}%%
flowchart TB
    FGA["src/fga.py (Arithmetic, 10 generators, SynergyArithmetic)"]
    GCALC["src/gcalc.py (Algebra, MV, Jet, oplus_h, minplus, rk4)"]
    PROB["src/problems.py (PROBLEMS, tex_len, run, main)"]
    VER["scripts/verify.py"]
    FIGS["scripts/figures.py"]
    TA["tests/test_axioms.py"]
    TP["tests/test_problems.py"]
    PROB -->|"imports"| FGA
    PROB -->|"imports"| GCALC
    VER -->|"imports"| FGA
    FIGS -->|"imports"| PROB
    FIGS -->|"imports"| GCALC
    FIGS -->|"reads"| RP["results_problems.json"]
    PROB -->|"writes"| RP
    PROB -->|"writes"| PT["paper/data/problems_table.tex"]
    VER -->|"writes"| RJ["results.json and paper/data/*.dat"]
    TA -->|"checks"| FGA
    TP -->|"checks"| PROB
    TP -->|"runs _selfcheck"| GCALC
```

| Building block | Responsibility | File |
|---|---|---|
| `Arithmetic` and generators | `g`, `g_inv` per model; induced `add`, `sub`, `neg`, `scale`, `div_scale`, `mul`, `div`, `power`, `mean`, `zero`, `one` | `src/fga.py` |
| `solve_monotone`, `lambert_w` | Newton iteration with step halving; Lambert W in the log domain | `src/fga.py` |
| `SynergyArithmetic` | Non-associative variant; `sub` raises `NotImplementedError` | `src/fga.py` |
| Generator calculus | Clifford algebra with chosen unit squares, jets, `oplus_h`, `(min, +)` product, RK4 integrator, `_selfcheck()` | `src/gcalc.py` |
| Problem catalogue | 20 problems with classical and new LaTeX notation and a numeric check each; writes JSON and a LaTeX table; exit code 1 on any failed check | `src/problems.py` |
| Verification | Laws in chart and original coordinates for 10 models, constants, Lambert cost, synergy defects; writes `results.json` and 3 `.dat` files | `scripts/verify.py` |
| Figures | Per-branch figures (PDF, PNG), 10 GIF animations, map and length figures; arguments select branches, `map`, `len` | `scripts/figures.py` |
| Papers | `paper_pl.tex`, `paper_en.tex` (shared preamble `fga.sty`), `generator_calculus_pl.tex` | `paper/` |

## 6. Runtime view

Main flow: `make all` (targets `verify problems test figures papers`, see `Makefile`).

```mermaid
%%{init: {"sequence": {"rightAngles": true}, "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif"}}}%%
sequenceDiagram
    participant U as Researcher
    participant V as scripts/verify.py
    participant P as src/problems.py
    participant T as pytest
    participant F as scripts/figures.py
    participant L as pdflatex
    U->>V: python scripts/verify.py
    V->>V: check laws, constants, Lambert, synergy
    V-->>U: results.json and paper/data/*.dat
    U->>P: python -m src.problems
    P->>P: run 20 checks, count symbols with tex_len
    P-->>U: results_problems.json and problems_table.tex, exit 0 or 1
    U->>T: python -m pytest -q
    T-->>U: pass or fail
    U->>F: python scripts/figures.py
    F->>F: read results_problems.json
    F-->>U: paper/figures/*.pdf, *.png, *.gif
    U->>L: pdflatex, twice per paper
    L-->>U: paper/*.pdf
```

## 7. Deployment view

The project runs from a source checkout; nothing is installed as a package.

| Environment | File | Steps | Artefacts |
|---|---|---|---|
| Local | `Makefile` | `verify`, `problems`, `test`, `figures` (depends on `problems`), `papers`, `clean` | files in the working tree |
| GitHub Actions, job `verify` | `.github/workflows/ci.yml` | `pip install -r requirements.txt`, `verify.py`, `src.problems`, `pytest -q` | `results` (both JSON files) |
| GitHub Actions, job `paper` | `.github/workflows/ci.yml` | `verify.py`, `src.problems`, 3 builds with `xu-cheng/latex-action@v3` | `pdf` (3 PDFs) |
| GitLab CI, stage `verify` | `.gitlab-ci.yml` | image `python:3.12-slim`, same steps as the GitHub job | JSON files, kept 30 days |
| GitLab CI, stage `paper` | `.gitlab-ci.yml` | image `texlive/texlive:latest`, `python3-numpy`, two `pdflatex` passes per paper | 3 PDFs, kept 30 days |

Neither CI runs `scripts/figures.py`; figures and GIFs are committed under
`paper/figures/`.

## 8. Crosscutting concepts

- **Two coordinate systems.** `verify.py` measures each law in the chart
  (`y = g(x)`) and in the original coordinates, so round-off and conditioning of
  `g` and `g⁻¹` are reported separately (module docstring).
- **Tolerance per problem.** Each problem check returns `resid` and `tol`;
  `run()` sets `ok = resid <= tol`.
- **Fixed random seed.** `check_laws` in `verify.py` uses `seed=7`.
- **Font fallback.** `figures.py` registers Latin Modern from
  `/usr/share/texmf-dist/...` when present and falls back to DejaVu Serif.
- **Language.** Code and README are English; the second paper, problem titles and
  figure captions are Polish.

## 9. Architecture decisions

- [ADR 0001: Every published number is generated by a script](adr/0001-all-numbers-generated-by-scripts.md)
- [ADR 0002: Lambert inverse solved in the log domain](adr/0002-log-domain-lambert-inverse.md)
- [ADR 0003: Synergy operator kept as a measured negative result](adr/0003-synergy-operator-as-measured-negative-result.md)
- [ADR 0004: One symbol-count rule for both notations](adr/0004-single-symbol-count-rule.md)

## 10. Quality requirements

| Scenario | Measure | Check |
|---|---|---|
| A generator loses associativity, neutral element or inverse | Test fails | `tests/test_axioms.py::test_group_axioms` (parametrised over 8 group models) |
| Power or harmonic arithmetic is claimed to be a group | Test fails | `test_power_arithmetic_is_a_monoid_without_inverses`, `test_harmonic_arithmetic_is_a_semigroup` |
| Synergy operator starts to look associative | Test fails | `test_synergy_is_not_an_arithmetic` |
| The two routes of a physics problem disagree | `python -m src.problems` exits 1; test fails | `tests/test_problems.py::test_two_notations_agree` |
| Generator calculus primitives break | Assertion error | `src/gcalc.py::_selfcheck`, run by `tests/test_problems.py` |

## 11. Risks and technical debt

- **Naive symbol count.** `tex_len` carries a `ponytail:` note: it is a symbol
  count, not a description length; the length comparison depends on it.
- **Imports through `sys.path`.** Scripts and tests insert the repository root
  into `sys.path`; moving a file breaks imports.
- **Committed binaries.** PDFs, PNGs and GIFs are tracked in git and can drift
  from the sources when a contributor skips `make figures` or `make papers`.
- **Unpinned TeX image.** GitLab uses `texlive/texlive:latest`, so a paper build
  can change without a change in the repository.
- **Heavy install in CI.** The `verify` jobs install `matplotlib` and `seaborn`
  from `requirements.txt`, although the checks need only `numpy`.

### Open questions

- `scripts/verify.py` writes `paper/data/lambert_error.dat`, but no file under
  `paper/` references it; the README calls `paper/data/*.dat` "data for the three
  figures".

## 12. Glossary

| Term | Meaning |
|---|---|
| Generator `g` | Bijection that defines the arithmetic |
| Chart | Linear coordinates `y = g(x)`, where `⊕` is ordinary addition |
| Group, monoid, semigroup | Structure classes used in the catalogue; a monoid lacks inverses, a semigroup also lacks a neutral element |
| Synergy operator | `a ⊕ₛ b = g⁻¹(g(a) + g(b) + 2√(s·(g(a)+g(b))))`, not associative for `s > 0` |
| Axes "scale", "unit", "temperature" | Three choices of the generator calculus: generator `g`, unit with `e² ∈ {+1, −1, 0}`, temperature `h` |
| Jet | Number with `ε^{n+1} = 0`, used to compute derivatives as arithmetic |
| `tex_len` | Function that counts symbols in a LaTeX formula |
