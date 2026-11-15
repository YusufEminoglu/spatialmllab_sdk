# Contributing to spatialmllab

Thank you for your interest in spatialmllab, the analytical core of the QGIS plugin
[02SpatialML](https://gitlab.com/geophilo1/zero2spatialml) without QGIS. Questions, bug reports,
method suggestions and merge requests are welcome.

## Getting help and reporting problems

- Ask questions and report bugs in the
  [issue tracker](https://gitlab.com/geophilo1/spatialmllab_sdk/-/work_items). Search it first;
  the tracker is public and readable without an account.
- A good bug report gives the package version (`python -m spatialmllab --version` or
  `spatialmllab.__version__`), the Python and NumPy versions, the operating system, a minimal
  reproducible example (the bundled `demo_landscape()` is often enough) and the result you
  expected.
- Problems with the QGIS dock or Processing algorithms belong in the
  [plugin tracker](https://gitlab.com/geophilo1/zero2spatialml/-/work_items).

## Development setup

```bash
git clone https://gitlab.com/geophilo1/spatialmllab_sdk.git
cd spatialmllab_sdk
python -m pip install -e ".[dev]"
```

## Proposing changes

1. Open an issue describing the change before large work, so that the design can be agreed.
2. Fork the project on GitLab and create a branch from `main`.
3. Keep NumPy the only required dependency. SciPy, scikit-learn, shapely and geopandas are
   optional and must be imported through `spatialmllab.optional`, with a NumPy fallback or a
   clear error when they are missing.
4. Add or update tests in `tests/`. A change to a method that the plugin also implements must
   keep agreement with the reference values in `tests/fixtures/reference_v1/`.
5. Add type annotations and docstrings to public functions, and update `README.md` when the
   public API changes.
6. Run the checks below and add an entry under `[Unreleased]` in `CHANGELOG.md`.
7. Open a merge request against `main`. CI runs the tests on Python 3.9, 3.11 and 3.13, ruff
   and mypy.

## Running the checks

```bash
python -m pytest tests/ -q --cov=spatialmllab
python -m ruff check src tests
python -m ruff format --check src tests
python -m mypy
```

## Governance and support

The project is maintained by Yusuf Eminoğlu, who reviews issues and merge requests and makes
releases. Support is provided on a best-effort basis through the issue tracker. Contributors who
make substantial contributions are listed in `CITATION.cff`.

## Code of conduct

Everyone taking part in this project is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
