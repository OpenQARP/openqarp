# Publish a browser (Pyodide) wheel, so a web page can install openqarp from PyPI

**Status:** Landed
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-28
**Tier:** Standard
**Branch:** feature/browser-wheel
**Green-lit:** waived by the author, 2026-12-29
**Scope:**
- C++: `src/qarpx/include/qarpx/parallel/thread_pool.h`,
  `src/qarpx/src/parallel/thread_pool.cpp` (no workers where there are no threads),
  `src/qarpx/CMakeLists.txt` (hidden symbols in the browser build),
  `src/qarpx/python/CMakeLists.txt` (linker option).
- Packaging and CI: `pyproject.toml` (`[tool.cibuildwheel.pyodide]`, one classifier),
  `.github/workflows/wheels.yml` (one job, `publish` waits for it, and the comment that
  counts the wheels).
- Docs: `docs/source/installation.rst` (new section, and the list of platforms under
  *Requirements*), `README.rst` and its mirror `docs/source/getting_started.rst` (the
  wheels badge, its alt text, and the sentence that lists the wheels),
  `RELEASING.md` (wheel count, pre-flight, the check after publishing, a failed build),
  `CHANGELOG.md`.
- `.gitignore`: `.pyodide_build/`, which a local build leaves in the source folder.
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
by cibuildwheel 4.1.0 on macOS arm64.  The two builds ran at the same time, with five
compile jobs each:

| | Python 3.13 | Python 3.14 |
|---|---|---|
| Installs by name in | Pyodide 0.29.4 and 0.29.5 | Pyodide 314.0.2 |
| Tag | `cp313-cp313-pyemscripten_2025_0_wasm32` | `cp314-cp314-pyemscripten_2026_0_wasm32` |
| Wheel | 1.4 MB | 1.4 MB |
| Build and the test command below | 238 s | 204 s |

- **Installing by name.**  With both wheels in one test index, `micropip` in Chrome took
  the matching one in Pyodide 0.29.5 and in 314.0.2, and 1000 shots of a mid-circuit
  measurement gave the exact result in both.  Pyodide 0.28.0, 0.28.3, 0.29.0 and 0.29.3
  refuse the 3.13 wheel: their `micropip` does not know the `pyemscripten` tag.
- **The Python test suite**, run in Pyodide 0.29.4 and 314.0.0 under Node, without the
  repository's own checks (`test_docs`, `test_stubs`, `test_templates`, `test_benchmarks`,
  `test_abi_stamp`, `test_import_time`, `test_conventions_*`), `test_mpi_config` and the
  SDK adapters (`test_integrations`, `test_emit`, `test_absorb`): 5250 tests pass on each.
  The same 18 fail and 13 error on both, for three reasons: 21 start another process,
  1 starts a Python thread, and 9 need an extra that was not installed.  None is a wrong
  number.

- **The test command below**, with the configuration of the API sketch: 772 pass and
  102 skip on each version.  Without the `thread_pool` change 15 of them fail with
  `RuntimeError: thread constructor failed`, cibuildwheel exits with 1, and there is no
  wheel.
- **Large registers.**  A 32-bit address space holds a statevector of 26 qubits at most.
  `statevector()` at 27 qubits raises `ValueError`, and at 28 or more it ends Python with
  `memory access out of bounds`.  Sampling raises up to 31 qubits and ends Python at 32.

The first two points were measured on wheels built without the hidden symbols described
under *Linking*, and hold on the wheels CI builds with them.

Not tried: Safari itself.

## Design

**Threads.**  A page has no threads: constructing a `std::thread` throws.
`global_thread_pool()` starts workers, so without a change every sampling run of 16 shots
or more with a mid-circuit measurement fails.  `thread_pool.h` gains a constant,
`kHasThreads`, false under Emscripten without pthreads.  Where it is false the pool starts
no workers and `submit` runs the task on the caller before it returns the future.  An
exception still reaches the caller through the future.  Results do not depend on this: the
shot partition and the per-shot seeds are fixed before scheduling.  Every other platform
compiles the code it compiles today.

The pool is also what noisy sampling from 16 shots and `transpile_parallel` with two or
more blocks run on.  `blas_threads.cpp` stays as it is: `QARP_BLAS_THREADS=pool` looks for
scipy's own OpenBLAS library, which Pyodide's scipy does not have.

**Linking.**  The Emscripten linker rejects `--exclude-libs`, which
`python/CMakeLists.txt` passes on every Unix.  The condition becomes
`UNIX AND NOT EMSCRIPTEN`.  The option keeps SymEngine's symbols from reaching other
extensions, and in a page that matters as well: Pyodide loads all extensions into one
table of symbols, where the first definition of a name wins.  Two small test extensions
that define the same C++ names showed it: the second one got the first one's values for a
function pointer, a weak function and a variable.  Built without the option, `qarpx`
exports 18,908 symbols, most of them SymEngine's.

Two settings close it, and both are needed.  `src/qarpx/CMakeLists.txt` compiles
everything with hidden visibility when the target is Emscripten, before it fetches
SymEngine; alone, that leaves 163 exports, most of them csim's functions, which its
`type.hpp` marks for export.  `PYODIDE_BUILD_EXPORTS=pyinit` tells the linker to export
the entry point only; alone, it leaves 6,313.  Together they leave 37: `PyInit_qarpx`, two
that WebAssembly needs, and type information of nanobind, Boost and the standard library.
The wheel is 0.6 MB smaller for it.

**Bindings.**  No signature changes, so `QARPX_ABI_VERSION` and `qarpx.pyi` stay.

**Configuration.**  `[tool.cibuildwheel.pyodide]` turns OpenMP off, downloads the pinned
Boost headers, and keeps the exports to the entry point.  The existing `build` list
(`cp311-*` to `cp314-*`) already selects the two Pyodide builds, and cibuildwheel's version
pins the Pyodide version of each.  `test-requires` stays without versions, so that `pip`
can take the newest `hypothesis` that has a wheel for each Python.

**CI.**  `wheels.yml` gains the job `build_browser_wheels`, one run per Python version, on
the same triggers as the others: tags, weekly, on demand.  It sets
`CIBW_PLATFORM: pyodide` and uploads its wheels as `cibw-wheels-pyodide-<python>`, because
`publish` collects the artifacts named `cibw-*`.  `publish` waits for it.  The per-change
`ci` stays as it is.

**Extras and dependencies.**  An extra works in a page when its packages have a browser or
pure-Python wheel.  Installed by name in Chrome:

| Extra | Pyodide 314.0.2 | Pyodide 0.29.5 |
|---|---|---|
| `[openfermion]` | works | needs a newer numpy, scipy and matplotlib than Pyodide has |
| `[oqtopus]` | installs; `RemoteOqtopusTransport` fails at its first call, which starts a thread | installs, but its SDK does not import |
| `[mps]` | no wheel for `numba` and `psutil` | the same, and needs a newer scipy |
| `[hypergraph]` | no wheel for `pandas<3` | needs a newer matplotlib than Pyodide has |
| `[convex-optim]` | no wheel for `scs` and three others | the same |
| `[cliffordt]` | no wheel for `numba`, `scs` and three others | the same |

`ipython`, a runtime dependency, is 2.5 to 3 MB of the 43 to 45 MB a first visit downloads.
Without it, everything but `qarp.plotting` imports.  Making `ipython` optional is not part
of this plan.

**Large registers.**  The crash above is not only the browser's.  The backend computes the
size of a statevector as `1 << n_qubits`, and 0.2.1 does not check it.  On macOS it ends
Python for `statevector()` on 50 qubits, and for 60 with a gate on it, and returns an empty
state for 64.  The size check is a bug fix with a regression test, merged on its own (#70),
and not part of this plan.  `installation.rst` names the limit of 26 qubits.

No convention changes: §13–§20 say nothing this touches.

### Decisions for the reviewer to confirm

The author decided the first two on 2026-12-28 and the third on 2026-12-29.

1. **Both Python versions are published.**  3.14 is what Pyodide ships now; 3.13 serves
   pages on Pyodide 0.29.4 and later 0.29 releases, and no earlier ones.  The second costs
   one more CI job.
2. **A failing browser build stops the release**, as any other wheel does.  The weekly run
   shows a break before a tag does.  The alternative, publishing without it, would leave
   pages that ask for the new version with an error.
3. **The size check for large registers and these wheels go out in one release.**  Without
   the check, one line of code with too many qubits ends the page's whole Python session.
   It is on `develop` (#70), so every wheel built from there has it.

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

In `src/qarpx/CMakeLists.txt`, before SymEngine is fetched:

```cmake
if(EMSCRIPTEN)
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()
```

In `pyproject.toml`:

```toml
[tool.cibuildwheel.pyodide]
environment = { PYODIDE_BUILD_EXPORTS = "pyinit" }
config-settings = { "cmake.define.QARP_USE_OPENMP" = "OFF", "cmake.define.QARP_FETCH_BOOST" = "ON" }
test-requires = ["pytest", "hypothesis"]
test-command = [
    "python {project}/scripts/ci/synthesis_smoke.py",
    "python -m pytest -p no:cacheprovider {project}/tests/test_transpiler {project}/tests/test_operators {project}/tests/test_algorithms/test_primitives {project}/tests/test_blocks/test_mcm_execution.py {project}/tests/test_devices/test_noise_model.py {project}/tests/test_algorithms/test_composite/test_qpe.py",
]
```

## Test plan

The tests exist already and carry their own oracles.  What is new is running them on the
browser wheel, inside cibuildwheel, before it can be published.  The set below has no test
that needs a process, a thread or an extra: 772 pass and 102 skip on both
versions, in 10 to 19 s.

| Test | Oracle | Location |
|---|---|---|
| Unitary synthesis on the built wheel | the input unitary, up to a global phase | `scripts/ci/synthesis_smoke.py` |
| Sampling through the pool: 1000 shots with mid-circuit measurements and feed-forward | analytic outcomes and a 5σ binomial bound | `tests/test_blocks/test_mcm_execution.py` |
| Noisy sampling through the pool | those tests' own references | `tests/test_algorithms/test_composite/test_qpe.py` |
| The test command fails on a browser wheel built without the `thread_pool` change | the platform: no thread can start | done on the trial build, see *Measured*; repeated once in Phase 1 |
| `transpile_parallel` on two blocks, and an exception thrown inside a pool task | the same blocks one at a time; the exception reaches the caller | by hand on the built wheel in Phase 1, recorded here |
| The wheel exports no SymEngine and no csim symbol | the export section of the WebAssembly module | by hand in Phase 1, recorded here |
| Operators, transpiler, primitives, noise models in WebAssembly | those tests' own references | `tests/test_operators`, `tests/test_transpiler`, `tests/test_algorithms/test_primitives`, `tests/test_devices/test_noise_model.py` |
| Native threading is unchanged | the existing C++ and Python threading tests | `src/qarpx/tests/test_cpu_budget.cpp`, `tests/test_engines/test_threading.py` |
| A page installs the built wheel by name and samples a circuit | analytic outcome | by hand in Chrome, Firefox and Safari in Phase 2, recorded here |

No notebook in `examples/`: the nightly runs those natively, so one could not show this.
The page in `installation.rst` is the example.

## Phases

### Phase 1 — The source builds for the browser

- [x] `kHasThreads`, the pool and `submit`; the linker condition; hidden symbols.
      *(2026-12-28)*
- [x] `[tool.cibuildwheel.pyodide]`, the classifier
      `Environment :: WebAssembly :: Emscripten`, and `.pyodide_build/` in `.gitignore`.
      *(2026-12-28)*
- [x] Both wheels build and pass the test command; the wheel without the `thread_pool`
      change fails it.  *(2026-12-28)*  macOS arm64: 772 pass and 102 skip on each, and 15
      fail without the change.  Each wheel has 37 exports (38 on top of #70), none of them
      SymEngine's or csim's.  On both, `transpile_parallel` on two blocks gives what
      `transpile` gives one at a time, and an exception thrown in a pool task reaches the
      caller.
- [x] The native C++ and Python suites pass.  *(2026-12-28)*  6826 Python tests.  Of the C++
      tests the three `BlasThreads` exit-handler ones fail on this Mac, as they do on
      `develop`.

### Phase 2 — CI and docs

- [x] `build_browser_wheels` in `wheels.yml`; `publish` needs it.  *(2026-12-28)*
- [x] `wheels` run on the branch by `workflow_dispatch`, green on Linux.  *(2026-12-29)*
      All 22 wheels build; 772 tests pass on each browser wheel.
- [x] `installation.rst`: a section with the page above and the limits (one thread, no
      processes, no GPU, 26 qubits, which extras work, which Pyodide goes with which
      Python); `README.rst` and its mirror; `RELEASING.md`; `CHANGELOG.md` under
      *Unreleased*.  *(2026-12-28)*
- [x] The page from `installation.rst`, against the built wheels, in Chrome 159, Firefox 162
      and WebKit 27.2, the engine of Safari, on Pyodide 314.0.2 and 0.29.5.
      *(2026-12-28)*

The wheels reach PyPI with the first release tagged after this lands.  The PR merges shortly
before that tag: `docs.openqarp.com` and the README on GitHub follow `develop`, and the page
fails until PyPI has the wheels.

## Deviations log

No version of this plan was green-lit.  Measured against `408cc47`, the last version before
the implementation:

- The size check and the wheels go out in one release, not in two.
- `RELEASING.md` asks for a `wheels` run before every release, not only after a C++ or
  packaging change, because the browser jobs run part of the test suite with unpinned
  packages.  It also says to open the page after publishing, and to re-run failed jobs when
  only a download failed.
- One comment in `wheels.yml` counts the wheels, not two.
