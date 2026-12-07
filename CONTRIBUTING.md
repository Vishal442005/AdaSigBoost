# Contributing to AdaSigBoost

Contributions, bug reports, and feature requests are welcome!

## Development Setup

```bash
git clone https://github.com/Vishal442005/AdaSigBoost.git
cd AdaSigBoost
pip install --no-build-isolation -e ".[dev]"
```

## Running Verification Checks

Before opening a pull request, please ensure all lint, type, and test checks pass:

```bash
ruff check adasigboost tests benchmarks examples
mypy adasigboost
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

## Reporting Issues

Please open an issue at https://github.com/Vishal442005/AdaSigBoost/issues with a minimal reproducible snippet, Python/OS version, and full traceback.
