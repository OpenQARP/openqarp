# Publish a browser (Pyodide) wheel, so a web page can install openqarp from PyPI

**Status:** Planned
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-28
**Tier:** Standard
**Branch:** feature/browser-wheel
**Green-lit:**
**Scope:**
- C++: `src/qarpx/include/qarpx/parallel/thread_pool.h`,
  `src/qarpx/src/parallel/thread_pool.cpp` (no workers where there are no threads),
  `src/qarpx/python/CMakeLists.txt` (linker option).
- Packaging and CI: `pyproject.toml` (`[tool.cibuildwheel.pyodide]`, one classifier),
  `.github/workflows/wheels.yml` (one job, and `publish` waits for it).
- Docs: `docs/source/installation.rst` (new section), `README.rst` and its mirror
  `docs/source/getting_started.rst` (the sentence that lists the wheels),
  `RELEASING.md` (wheel count, pre-flight), `CHANGELOG.md`.
- Records: `docs/contributions/browser_wheel_plan.md` (this file),
  `docs/contributions/README.md` (index row).

---

## Why

Pyodide is CPython compiled to WebAssembly.  It runs Python inside a web page, with numpy,
scipy, sympy, networkx and matplotlib available, so a page can run real code with nothing
installed on the reader's machine: runnable documentation, course material, demos.

openqarp cannot be used that way today.  PyPI has its wheels for Linux, macOS and Windows
only, and `micropip.install("openqarp==0.2.1")` in Pyodide 0.29.5 ends in
`ValueError: Can't find a pure Python 3 wheel for 'openqarp==0.2.1'`.  Whoever wants it
in a page has to patch the C++ source, compile it with Emscripten and host the wheel.

Browser wheels are now ordinary PyPI files: PEP 783 is accepted, PyPI takes the
`pyemscripten_<year>_<patch>_wasm32` tags, and cibuildwheel 4.1.0, which `wheels.yml`
already uses, builds them.

### Measured

A trial build at `develop` `9a46353` with a patch equivalent to the source changes below,
by cibuildwheel 4.1.0 on macOS arm64 with five compile jobs:

| | Python 3.13 | Python 3.14 |
|---|---|---|
| Runs in | Pyodide 0.28 and 0.29 | Pyodide 314 |
| Tag | `cp313-cp313-pyemscripten_2025_0_wasm32` | `cp314-cp314-pyemscripten_2026_0_wasm32` |
| Wheel | 2.0 MB | 2.0 MB |
| Build and `synthesis_smoke.py` | 290 s | 330 s |

- **Installing by name.**  With both wheels in one test index, `micropip` in Chrome took
  the matching one in Pyodide 0.29.5 and in 314.0.2, and 1000 shots of a mid-circuit
  measurement gave the exact result in both.
- **The Python test suite**, run in Pyodide 0.29.4 and 314.0.0 under Node, without the
  repository's own checks (`test_docs`, `test_stubs`, `test_templates`, `test_benchmarks`,
  `test_abi_stamp`, `test_import_time`, `test_conventions_*`), `test_mpi_config` and the
  SDK adapters (`test_integrations`, `test_emit`, `test_absorb`): 5250 tests pass on each.
  The same 18 fail and 13 error on both, for three reasons: 21 start another process,
  1 starts a Python thread, and 9 need an extra that was not installed.  None is a wrong
  number.

Not tried: the build on a Linux runner, Safari and Firefox.

## Design

**Threads.**  A page has no threads: constructing a `std::thread` throws.
`global_thread_pool()` starts workers, so without a change every sampling run of 16 shots
or more with a mid-circuit measurement fails.  `thread_pool.h` gains a constant,
`kHasThreads`, false under Emscripten without pthreads.  Where it is false the pool starts
no workers and `submit` runs the task on the caller before it returns the future.  An
exception still reaches the caller through the future.  Results do not depend on this: the
shot partition and the per-shot seeds are fixed before scheduling.  Every other platform
compiles the code it compiles today.

**Linking.**  The Emscripten linker rejects `--exclude-libs`, which
`python/CMakeLists.txt` passes on every Unix.  The condition becomes
`UNIX AND NOT EMSCRIPTEN`.  The option keeps SymEngine's symbols from reaching other
extensions; Pyodide links extensions as side modules that export only `PyInit_qarpx`, so
nothing is lost.

**Bindings.**  No signature changes, so `QARPX_ABI_VERSION` and `qarpx.pyi` stay.

**Configuration.**  `[tool.cibuildwheel.pyodide]` turns OpenMP off and downloads the
pinned Boost headers.  The existing `build` list (`cp311-*` to `cp314-*`) already selects
the two Pyodide builds, and cibuildwheel's version pins the Pyodide version of each.

**CI.**  `wheels.yml` gains the job `build_browser_wheels`, one run per Python version, on
the same triggers as the others: tags, weekly, on demand.  `publish` waits for it.  The
per-change `ci` stays as it is.

**Extras and dependencies.**  An extra works in a page when its packages have a browser or
pure-Python wheel.  `ipython`, a runtime dependency, brings 12 more packages with it; a
page that wants a shorter download loads the other dependencies from Pyodide and installs
with `deps=False`.  Making `ipython` optional is not part of this plan.

No convention changes: §13–§20 say nothing this touches.

### Decisions for the reviewer to confirm

1. **Both Python versions are published.**  3.14 is what Pyodide ships now; 3.13 keeps
   pages on Pyodide 0.28 and 0.29 working.  The second costs one more CI job.
2. **A failing browser build stops the release**, as any other wheel does.  The weekly run
   shows a break before a tag does.  The alternative, publishing without it, would leave
   pages that ask for the new version with an error.

### Considered and not chosen

- **A recipe in Pyodide's own package set.**  It ties openqarp's version to Pyodide's
  releases, and PEP 783 moves packages the other way, to PyPI.
- **Building it outside this repository.**  The two source changes would be a patch to
  carry forward on every release.

## API sketch

No Python API changes.  What a page can do afterwards:

```html
<script src="https://cdn.jsdelivr.net/pyodide/v314.0.2/full/pyodide.js"></script>
<script type="module">
  const py = await loadPyodide();
  await py.loadPackage("micropip");
  await py.runPythonAsync(`
import micropip
await micropip.install("openqarp==X.Y.Z")
import qarp
`);
</script>
```

In C++ (`thread_pool.h`):

```cpp
/// False where the platform cannot start a thread: the pool then has no
/// workers and `submit` runs the task on the caller.
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
inline constexpr bool kHasThreads = false;
#else
inline constexpr bool kHasThreads = true;
#endif
```

In `pyproject.toml`:

```toml
[tool.cibuildwheel.pyodide]
config-settings = { "cmake.define.QARP_USE_OPENMP" = "OFF", "cmake.define.QARP_FETCH_BOOST" = "ON" }
test-requires = ["pytest", "hypothesis"]
test-command = [
    "python {project}/scripts/ci/synthesis_smoke.py",
    "python -m pytest -p no:cacheprovider {project}/tests/test_transpiler {project}/tests/test_operators {project}/tests/test_algorithms/test_primitives {project}/tests/test_blocks/test_mcm_execution.py",
]
```

## Test plan

The tests exist already and carry their own oracles.  What is new is running them on the
browser wheel, inside cibuildwheel, before it can be published.  The set below has no test
that needs a process, a thread or an extra: 717 pass and 102 skip, in about 16 s, on both
versions.

| Test | Oracle | Location |
|---|---|---|
| Unitary synthesis on the built wheel | the input unitary, up to a global phase | `scripts/ci/synthesis_smoke.py` |
| Sampling through the pool: 1000 shots with mid-circuit measurements and feed-forward | analytic outcomes and a 5σ binomial bound | `tests/test_blocks/test_mcm_execution.py` |
| The same file fails on a browser wheel built without the `thread_pool` change | the platform: no thread can start | run once in Phase 1, recorded here |
| Operators, transpiler, primitives in WebAssembly | those tests' own references | `tests/test_operators`, `tests/test_transpiler`, `tests/test_algorithms/test_primitives` |
| Native threading is unchanged | the existing C++ and Python threading tests | `src/qarpx/tests/test_cpu_budget.cpp`, `tests/test_engines/test_threading.py` |
| A page installs the built wheel by name and samples a circuit | analytic outcome | by hand in Chrome, Firefox and Safari in Phase 2, recorded here |

No notebook in `examples/`: the nightly runs those natively, so one could not show this.
The page in `installation.rst` is the example.

## Phases

### Phase 1 — The source builds for the browser

- [ ] `kHasThreads`, the pool and `submit`; the linker condition.
- [ ] `[tool.cibuildwheel.pyodide]` and the classifier
      `Environment :: WebAssembly :: Emscripten`.
- [ ] Both wheels build and pass the test command; the wheel without the `thread_pool`
      change fails it.
- [ ] The native C++ and Python suites pass.

### Phase 2 — CI and docs

- [ ] `build_browser_wheels` in `wheels.yml`; `publish` needs it.
- [ ] `wheels` run on the branch by `workflow_dispatch`, green on Linux.
- [ ] `installation.rst`: a section with the page above and the limits (one thread, no
      processes, no GPU, which extras work, which Pyodide goes with which Python);
      `README.rst` and its mirror; `RELEASING.md`; `CHANGELOG.md` under *Unreleased*.
- [ ] The page from `installation.rst`, against the built wheel, in Chrome, Firefox and
      Safari.

The wheels reach PyPI with the first release tagged after this lands.

## Deviations log

- (empty — deviations from the green-lit plan are declared in the PR's
  "Deviations from plan" section and folded back here before merge; silent
  drift is the violation)
