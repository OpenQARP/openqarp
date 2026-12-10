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
2. Rename the package directory `src/qarp_extension_template/` and the
   `name` in `pyproject.toml`.
3. Replace `LICENSE` with the licence of your extension.
4. Keep the pin `openqarp~=X.Y.Z`.  It admits every patch release of one minor
   series, and the extension contract does not change within one.
5. Replace the engine with your own and keep `tests/test_engine.py` calling
   `qarp.testing.check_engine` on it.

## Install and test

```
pip install -e ".[test]"
pytest
```

`check_engine` runs the conformance checks of the contract: structure, result
shapes, capability rejections, seeding, build reuse and, for a noiseless
engine, analytic values.  A failure names the check and the §20 clause it
enforces.
