# VisForge

## Python

Use the Python environment VisForge is installed in for every Python command
in this repository (never the system Python). If VisForge is not installed
yet, install it in editable mode:

```bash
python -m pip install -e ".[openpmd,test]"
```

## CLI

Run VisForge through that environment:

```bash
visforge
```

## Tests

Run tests through that environment:

```bash
python -m pytest
```

Integration tests need the local CarpetX sample data. Point
`VISFORGE_TEST_DATA` at it to run them; they are skipped otherwise:

```bash
VISFORGE_TEST_DATA=/path/to/TestOutput2D python -m pytest
```
