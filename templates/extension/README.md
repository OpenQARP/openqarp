# OpenQARP extension template

A minimal installable package that extends OpenQARP from its own repository.
Copy this directory to start an extension.  The extension contract it follows
is §20 of the OpenQARP conventions (`docs/contracts/qarp_conventions.md`), and
the guide is the *Extensions* page of the documentation.

The package holds one engine, `CrosstalkEngine(p, seed=None, n_shots=10_000)`.
It simulates the circuit as written and, after every two-qubit gate, applies a Z
error with probability `p` to each neighbouring spectator qubit, through a
`qarpx.PauliChannelTable`.  A spectator is a qubit at logical index ±1 from a
gate qubit that the gate does not act on.

## Start an extension from it

1. Copy `templates/extension/` out of the OpenQARP repository.
2. Rename the package directory `src/qarp_extension_template/`, the `name` in
   `pyproject.toml` and the import in `tests/test_engine.py`.
3. Replace `LICENSE` with the licence of your extension.
4. Pin the OpenQARP release you build on as `openqarp~=X.Y.Z`.  The pin admits
   the later patch releases of that minor series, within which the extension
   contract does not change.
5. Replace the engine with your own and keep `tests/test_engine.py` calling
   `qarp.testing.check_engine` on it.
6. Add `[tool.ruff]` settings to `pyproject.toml`.  Inside the OpenQARP
   repository the template is linted by the root configuration; a copy needs
   its own `line-length` and `[tool.ruff.lint.isort]` `known-first-party`.

## Install and test

```
pip install -e ".[test]"
pytest
```

To develop against an OpenQARP checkout instead of a release, install the
checkout first and this package with `pip install --no-deps -e .`, so pip does
not replace the checkout with the pinned release.

`check_engine` runs the conformance checks of the contract: structure, result
shapes, capability rejections, seeding, build reuse and, for a noiseless
engine, analytic values.  A failure names the check and the §20 clause it
enforces.
