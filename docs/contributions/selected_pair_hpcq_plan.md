# Validate QPU-guided selected-pair preparation and GPU QMC on stretched N₂

**Status:** Planned  
**Author:** OpenQARP research team (+ Codex)  
**Date:** 2026-12-01  
**Tier:** Standard  
**Branch:** Local draft on `research/selected_pairs_qmc`  
**Green-lit:**  
**Execution order:** Simulator first. Physical QPU validation is deferred until a device allocation is available.
**Scope:** This plan and its index row in `docs/contributions/README.md`. Proposed implementation is limited to `examples/selected_pairs/hybrid_qmc/workflow.py`, `examples/selected_pairs/hybrid_qmc/overlap.py`, `examples/selected_pairs/hybrid_qmc/run_n2.sh`, `examples/selected_pairs/hybrid_qmc/README.md`, and `tests/test_algorithms/test_composite/test_selected_pair_hpcq.py`. Run receipts belong in local run directories. The first implementation reuses the existing pair blocks, sparse exact provider and native QMC worker. Public APIs, bindings and new hardware backends are outside this contribution. Hardware allocations and any later publication require owner approval.

---

## Why

The previous stretched N₂ work established two pieces of this workflow. Job 122869 reached a final mean of 3.85 mHa above FCI with 3.04 mHa seed sample standard deviation and 10,000 walkers, using a historically FCI-informed third angle and exact sparse coefficients. A later CPU pilot obtained a 77-determinant target with 69.85% squared FCI overlap. Fitting three pairs gave 62.14% squared FCI overlap versus 61.96% for energy-only selection. The two preparations averaged 307.00 and 306.75 off-diagonal entries above $10^{-10}$ Ha across the same four columns and took 5.67 ms each for 580 cold coefficient requests. Their upfront CPU costs were about 1.92 s and 5.5 ms, respectively. The longer value includes training and fitting all 25 checkpoints. [Historical QMC run](selected_pair_rotations_plan.md#job-122869-passed-the-three-rotation-convergence-screen) · [Sparse-reference study](../../examples/selected_pairs/research_n2_target_fit/README.md)

The immediate experiment combines simulated finite-shot overlap fitting with actual exact sparse GPU QMC. It tests the handoff and whether a state selected from simulated measurement counts can reach the same energy target as a strong classical baseline. Physical QPU feasibility, noise and cost will be tested in a later campaign once a device is available.

## Design

**Freeze the problem and the reference circuit.** Use the existing 2.00 Å RHF/STO-3G orbitals and integrals, the archived signed Hamiltonian in the interleaved LSB convention, 10 spatial orbitals, 20 spin orbitals, and the 7α/7β sector with 14,400 determinants. Verify the fixture, basis order, source/build stamps, FCI energy and archive hashes. Choose the reference circuit using Hamiltonian information alone. Start with a short energy-trained, spin-projection-preserving singles/doubles circuit using the compact pilot's 19 appended excitations as a **declared budget**. Produce the gate list afresh from the energy-only rule and freeze the angles before loading the FCI vector. The previously observed near-70% squared overlap informs that budget. In the new run, overlap to FCI is a held-out diagnostic, with roughly 70% as a target. It never changes the gate budget, the selected checkpoint or the fit. A reference may come from another preparation method if it supplies the same signed encoding and verified circuit and cost metadata.

**Fit in a bounded walker basis.** Use the frozen HF label, ordered zero-based occupied-to-virtual pairs and radians. At most three rotations define $V$. The host generates up to eight bare determinants per rotated determinant as a signed sparse map. $K_{ji}=\langle j|V^\dagger HV|i\rangle$ costs at most 64 bare Hamiltonian lookups before applying the existing sparse index. The workflow keeps only required coefficients and bounded caches. Candidate selection, sparse oracles and production phases use no full many-body vectors or matrices.

- **Energy-only control.** Generate candidates from the same Hamiltonian-based pool and start from the archived-style nested search. Refine all active angles on a bounded shortlist by the sparse trial energy. Use the strongest admissible outcome from this search as the primary classical comparator. Include the unrefined historical energy-only choice in diagnostics.
- **Finite-shot overlap fit.** Sample the reference in the determinant basis once to estimate an upper bound on fidelity for each candidate's structural support. Each candidate overlaps only with reference amplitude on that support. Screen with simultaneous confidence bounds. Use repeated preparations of the reference followed by the candidate $V^\dagger$, and measure the HF return rate. Keep the same three-rotation limit and angle range $[-\pi/4,\pi/4]$. Include the energy control's pair sequence in the shortlist and use its fitted angles as one starting point. Update angles by bounded coordinate sweeps on the simulator's shot estimates. The same fitter will later consume physical counts. Use the exact HF return count divided by all executed shots as the primary observable. Also report symmetry-valid yield and any conditional or mitigated estimates.
- **Classical diagnostics.** Use exact sparse overlap as the reference for the simulator fit. Report how finite shots change the selected angles and pair sequence. A later physical run can also measure changes caused by device noise. Energy refinement after reference-based screening can be evaluated as a separately labelled arm.
- **Preflight and freeze candidates.** On the four archived walker source labels, compare the mean count above $10^{-10}$ Ha and the number of entries carrying 90% of off-diagonal squared weight. The proposed ceilings are 110% of the energy-only control for each mean and 125% for the median cold coefficient time on 580 matched requests. Record the individual columns and maximum call cost. Compare at least 64 signed, structurally chosen entries per arm with independent Slater–Condon contractions using the frozen integrals and independently prepared bra/ket states. Require absolute error at most $10^{-8}$ Ha with nonzero diagonals, nonzero off-diagonals and Hermitian reversals. Freeze the selected rotations and provenance before the QMC worker can read them.

**Bound the simulated measurement campaign.** Reuse the existing sparse Born-probability replay. It computes the ideal HF return probability from sparse amplitudes and draws finite-shot counts from that probability. Exercise the same screening, echo scheduling, confirmation, count validation and fit logic intended for the QPU. Validate signs, inverse order and bit mapping with independent small circuit simulations. Keep the 20-qubit molecular path sparse. Record the simulator method, seed, simulated shots, logical depth and gate counts, and actual CPU or GPU compute time. Physical QPU submissions and shots are zero in this phase.

Use at most four shortlisted sequences including the energy-only baseline, 96 exploratory echo settings at 1,024 shots each, 8,192 shared basis-screening shots, and up to 65,536 independent confirmation shots per finalist under the **500,000 total simulated-shot cap**. Use simultaneous 95% binomial intervals across candidates and predeclared shot looks, with agreement in both confirmation blocks. Keep optimization and confirmation counts separate. If the simulated fit ties, remains inconclusive or fails the sparsity check, the smoke can still validate the handoff with the energy-only fallback. A distinct admissible overlap fit is the prerequisite for the long comparison.

**Preserve the hardware interface.** Keep the existing `Sampler` and `CompositeBlock` circuit export, signed LSB mapping and OpenQASM receipts. In simulated mode, verify the frozen problem, circuit hashes, shot ledger, coefficient preflight and fit identity before allowing GPU evolution. Record the source as simulated in every receipt. Synthetic fixtures with hand-authored counts remain available for offline tests. When a physical device is available, require its compiled routing receipt before execution and import raw counts with layout and calibration metadata. Use a separate physical shot ledger and record routed costs, service time and queue time. [QARP conventions §§13–15 and §§17–19](../contracts/qarp_conventions.md)

**Handoff and GPU evolution.** Pass a small sealed fit receipt into the existing resident exact QMC path. Initialize walkers at the HF label in the rotated frame, so the physical trial is $V|\mathrm{HF}\rangle$. The CPU filters structural zeros, evaluates signed coefficients, and caches them on demand. The GPU propagates and aggregates walkers. The fit finishes before propagation, and the same preparation is reused across fresh seeds. The GPU QMC loop uses the classical coefficient provider throughout. The worker checks environment, native source stamp and compute-node capability using the existing Azalea launcher conventions.

**Portability after the N₂ experiment.** Keep the artifact interface dependent on an ordered computational-basis encoding, a sector predicate, bounded signed rotations and a sparse Hamiltonian entry provider. Put orbital or graph heuristics in the example's workload description.

- **Materials | Fermi–Hubbard.** Next, use a half-filled open $2\times 2$ lattice at $U/t=4$ with $N_\uparrow=N_\downarrow=2$. Use a number-conserving Hamiltonian-variational reference and shortlist site, bond or orbital rotations that preserve the electron sector. Compare local hopping and spin correlations as well as energy against an independent small-sector calculation. The QPU-to-GPU handoff, sparse provider and cost accounting carry over. The candidate pool and basis change require a separate validation. [Hubbard variational hardware study](https://arxiv.org/abs/2112.02025)
- **Finance and combinatorial optimization | Ising/QUBO.** Start with MaxCut and a synthetic cardinality-constrained selection problem. Use bit flips for unrestricted problems and bit exchanges for fixed Hamming weight. Compare feasible-solution quality, target success probability and time to target against classical optimization and direct quantum sampling. A diagonal cost Hamiltonian only reweights the bitstrings already in the physical starting state's support under imaginary-time evolution. With the same three two-level rotations and a single starting label, that support contains at most eight strings. For a genuine GPU search, a follow-up would need a broader physical starting ensemble or a separately validated exploration rule, for example non-diagonal evolution with a constraint-preserving mixer and final scoring under the original objective. A QPU reference with broad support can help propose a stronger shortlist. Whenever the GPU stage reweights a fixed shortlist, use direct classical scoring of those same strings as the primary control. [Alternating quantum optimization](https://arxiv.org/abs/1411.4028)

## API sketch

The entry point is an experiment CLI. Start with the simulator replay and use the existing Slurm launcher for an approved GPU allocation. The launcher accepts reproducible simulator receipts in explicit simulated mode. It checks source, input and circuit hashes, replays the recorded counts and confirms the selected fit before admitting execution.

```text
workflow.py freeze --fixture PATH --reference-builder NAME --output RUN
workflow.py replay --run RUN
workflow.py plan-qpu --run RUN [--previous-counts JSONL] --output CIRCUIT_BATCH
workflow.py check-qpu --run RUN --batch NN --compiled JSON --compile-seconds SECONDS
workflow.py fit --run RUN --counts JSONL --output FIT_RECEIPT
workflow.py compare --mode simulated --run RUN --panel GPU_RECEIPT
run_n2.sh --dry-run RUN --mode simulated [--smoke]
run_n2.sh RUN --mode simulated [--smoke]
```

`freeze` writes input, protocol and reference hashes and the classical energy baseline. `plan-qpu` emits the next predeclared batch within the remaining settings and shot limits. `fit` verifies shot receipts and produces a checksummed handoff with the chosen ordered rotations, objective, source and basis identifiers, admitted resource totals and decision status. GPU output records energy window sums and per-seed histories, provider and native counters, timing and memory. `compare` reads FCI scores after the fit is frozen, computes the declared decision criteria and emits raw links and a summary.

## Test plan

| Test | Independent oracle | Location |
|---|---|---|
| Inverse circuit reports the squared overlap in LSB order, including a nonzero reference and a signed rotation | Analytic two-level probability and sparse signed state preparation with literal fermionic creation and annihilation rules | `tests/test_algorithms/test_composite/test_selected_pair_hpcq.py` |
| Support screening retains candidates under uncertainty, and fitting uses valid independent confirmation counts | Hand-computed support mass and enumerated binomial coverage on a small fixture | Same test file |
| Finite shots, layout order, counters and checksum failures work through the export/import entry points | Synthetic hardware receipt with literal bitstring counts, explicit routing permutation and known shot total | Same test file |
| Sparse $K_{ji}$ agrees with the molecule oracle and captures cache/reversal behavior | Independently signed Slater–Condon contraction on frozen integrals with directed requests including reversals | Same test file and N₂ run receipt |
| The GPU consumer admits a verified simulated fit and starts from the intended state | Analytic signed two-determinant propagation and frozen fit receipt with a QPU stub that fails if called | Same test file and GPU smoke receipt |
| Window, cache and resource reporting computes the correct decision | Hand-worked three-seed ratio-of-sums, sample SD and sustained-window cases including a failing last window, plus independent recomputation from recorded molecular histories | Same test file and comparison receipt |

## Phases

### Phase 1 — Reproduce the sparse CPU preparation and seal the handoff

- [x] Reuse the frozen N₂ fixture and reproduce the three-pair energy control and sparse reference preparation with an energy-selected, fixed reference budget. Verify signs, support, the 580-request cost panel and numerical coefficients. *(2026-12-01)*
- [x] Implement the dry-run, fit and receipt interfaces. Execute ideal sparse and finite-shot replay with synthetic hardware receipts. Freeze the FCI-free selection protocol, proposed cost ceilings, seeds and window schedule. *(2026-12-01)*

The offline replay exported 54 distinct logical circuits across 95 settings and consumed 356,352 simulated shots. It reached an inconclusive overlap ranking and retained the refined energy-only state. The largest signed Slater–Condon discrepancy was 3.99e−13 Ha over 195 directed comparisons. The deepest exported overlap circuit had logical depth 682 and 624 two-qubit gates. These are ideal sparse replay counts and exported logical circuit metrics.

### Phase 2 — Validate the simulated fit on the GPU

- [x] Add an explicit simulator mode to the launcher and report. Admit only a sealed replay receipt with matching circuit, input and fit hashes and a passing signed coefficient check. Preserve the simulation provenance through QMC and reporting. *(2026-12-01)*
- [x] Run a bounded Azalea smoke after approval with one seed, 10,000 walkers, 160 steps and a 15-minute allocation. Admit the energy-only fallback for this integration check. Verify native GPU capability, the initial HF label, sparse coefficient cache and the signed energy history. Mark a fallback handoff as an integration result. *(2026-12-01)*

Job 135543 exited during path resolution before starting a GPU step. The corrected launcher completed job 135552 in 55 s with exit `0:0`. The audited handoff initialized the HF label with the energy-selected three-pair fallback, and the native path completed all 160 steps. Over 4,116,418 directed requests, the host filtered 3,735,402 structural zeros, evaluated 50,089 exact coefficients and reused 330,927 cached coefficients. The worker peaked at 695 MiB sampled host RSS and 522 MiB GPU memory. The separate Slurm maximum RSS was 932 MiB. Projected energy after burn-in was −107.359988490 Ha, 95.17 mHa above FCI. The job establishes simulated-readout integration on Azalea. The distinct fit required for Phase 3 remains pending.

The frozen sparse comparison showed that the 77-determinant reference had **69.85% squared FCI overlap**. The exact three-pair fit used eight determinants, captured **94.28% squared overlap with the reference**, and reached **62.14% squared FCI overlap**. The refined energy-only control used eight determinants and reached **62.20%**. The compression therefore worked well. Perfect overlap measurements would yield a very similar state in this N₂ case. The fallback smoke and this compression result motivate the planned independent Hubbard screen before spending GPU time on a second convergence panel.

### Phase 3 — End-to-end simulated-readout experiments

#### Hubbard convergence and timestep confirmation

- [x] Run the frozen energy-selected and reference-fitted preparations from job 135612 with 10,000 initial walkers and five fresh matched seeds (8231, 9341, 10453, 11549, 12671). Alternate which arm runs first. Use a common initial population-control shift of $0t$, the same threshold and proposals, and a fresh bounded coefficient cache for every trajectory. Run 3,200 steps at $\Delta\tau t=0.005$. Discard the first 400 steps and score consecutive nonoverlapping 400-step windows by the ratio of signed projected numerator and reference population sums. *(2026-12-02, job 135717)*

The acceptance rule requires absolute mean error and across-seed sample standard deviation at most $0.01t$ in each of the two final windows. For a passing arm, report the first two-window confirmation in the final passing streak, cumulative work at that point, and the archived preparation charge once. The Hubbard pilot uses a classically proposed fit with simulated finite-shot admission. The half-timestep check repeats the same seeds and physical windows, halves shift damping and requires the same convergence targets plus agreement of the two matched terminal means within $0.01t$. Each panel uses one GPU, two CPUs, 6 GiB host memory and a sampled 4 GiB GPU ceiling. The 10,000-walker runs did not qualify for the half-timestep check.

Job **135717** completed all ten trajectories and all four signed GPU checks. Slurm reported exit `0:0` and **2 min 52 s** elapsed on `gpu05`. The monitored worker took 147.21 s and peaked at **468 MiB sampled host RSS** and **520 MiB sampled GPU memory**. The run used commit `74276fb230b25fa2110efd94f35b10970d32a2fa` and the stamped `qarp4` ABI 17 build from job 135612. Input, build, source and output checksums matched. All windows were recomputed independently from the 32,000 trajectory rows. The local receipt is under `private/validation/hubbard-2x2-fit-20261201T150615-2/gpu-phase3-135717/`.

| Hubbard arm | Steps 2401–2800 signed mean error / sample SD ($t$) | Steps 2801–3200 signed mean error / sample SD ($t$) | Passing final windows |
| --- | ---: | ---: | ---: |
| Energy-selected | +0.007450 / 0.022830 | −0.008380 / 0.008645 | 1 of 2 |
| Reference-fitted | +0.013109 / 0.019438 | −0.006644 / 0.014043 | 0 of 2 |

The reference fit first entered the mean-error band in steps 1201–1600, ahead of the control in steps 2001–2400. Its spread exceeded the ceiling in every window. The control passed the final window alone, so neither arm satisfied sustained confirmation and the half-timestep gate stayed closed. Both full horizons used similar trajectory wall time (71.12 s control, 70.34 s fit) and exact host coefficient work (18,878,304 control, 18,691,753 fit). The control made 19,069,554 directed coefficient requests with 191,250 cache hits. The fit made 18,884,681 requests with 192,928 hits. The 4,096 archived shots were deterministically replayed for a 1.30 s CPU timing measurement. The job issued zero physical QPU circuits, submissions or shots and used no fresh readout data. Time and cost to target remain unmeasured for both arms.

- [x] Extend both Hubbard arms to 6,400 steps at $\Delta\tau t=0.005$, keeping the five seeds, 10,000 walkers, 400-step burn-in and 400-step windows from job 135717. Restart each trajectory from step zero with its original seed. The same final-window accuracy and spread gates apply. If an arm passes, the conditional half-timestep run uses 12,800 steps at $\Delta\tau t=0.0025$ and 800-step windows. *(2026-12-02, job 135806)*

Job **135806** completed all ten longer trajectories and all four signed GPU checks on `gpu03` with exit `0:0` in **6 min 57 s**. The first 3,200 steps of every trajectory matched job 135717 exactly. Audit of all 64,000 steps and all 30 scored windows reproduced the result and verified the input, source, build and output checksums. The monitored worker took 400.20 s and peaked at **453 MiB sampled host RSS** and **520 MiB sampled GPU memory**. Slurm reported 518 MiB maximum RSS for the Python step. The run used commit `74276fb230b25fa2110efd94f35b10970d32a2fa` and the stamped `qarp4` ABI 17 build.

| Hubbard arm | Steps 5601–6000 signed mean error / sample SD ($t$) | Steps 6001–6400 signed mean error / sample SD ($t$) | Passing final windows |
| --- | ---: | ---: | ---: |
| Energy-selected | +0.008607 / 0.026445 | −0.009177 / 0.024510 | 0 of 2 |
| Reference-fitted | +0.008680 / 0.009000 | −0.006804 / 0.014091 | 1 of 2 |

Both arms had mean errors within $0.01t$ in each final window. The across-seed spread blocked sustained confirmation for both, so the half-timestep gate remained closed. Summed trajectory wall times were 204.13 s for energy selection and 191.17 s for the reference fit. The host evaluated 38,468,629 and 37,444,183 exact coefficients and recorded 382,561 and 387,636 cache hits, respectively. A deterministic replay of 4,096 archived ideal shots charged 1.18 s of CPU time. The longer trajectory used zero fresh readout shots or physical QPU resources. The local receipt is under `private/validation/hubbard-2x2-fit-20261201T150615-2/gpu-phase3-long-135806/`.

- [x] Repeat the job 135806 panel with 40,000 initial walkers per trajectory. Scale the population-control threshold from 10,000 to 40,000 to preserve its ratio to the initial population. Keep the frozen arms, five matched seeds, 6,400 steps, timestep, damping, burn-in, 400-step windows and both $0.01t$ gates. *(2026-12-02, job 135809)* [40,000-walker launcher](../../examples/selected_pairs/hybrid_qmc/README.md#hubbard-40000-walker-panel)

Job **135809** completed all ten trajectories and four signed probes on `gpu03` with exit `0:0` in **8 min 44 s**. The monitored worker took 508.88 s with **467 MiB sampled host RSS** and **520 MiB sampled GPU memory**. The run used commit `74276fb230b25fa2110efd94f35b10970d32a2fa` and the stamped `qarp4` ABI 17 build. The audit recomputed all 30 scored windows from 64,000 steps and matched the frozen-input, source, build and output checksums.

| Hubbard arm | Steps 5601–6000 signed mean error / sample SD ($t$) | Steps 6001–6400 signed mean error / sample SD ($t$) | Result |
| --- | ---: | ---: | ---: |
| Energy-selected | −0.001909 / 0.011743 | −0.006025 / 0.005059 | Final window only |
| Reference-fitted | −0.001907 / 0.009462 | −0.002237 / 0.007703 | Both final windows passed |

The reference-fitted arm first confirmed at **step 4,000** in a passing streak spanning the final eight windows. Its charged time was **161.44 s** summed over five trajectory prefixes plus preparation. The prefixes used 25,471,345 coefficient requests, including 25,229,859 exact evaluations and 241,486 cache hits. Full-horizon trajectory times were 257.60 s for the control and 246.58 s for the fit. Their exact coefficient counts were 40,858,676 and 40,118,118, respectively. The control reached the target in some windows, with no sustained confirmation at the end. The test used zero fresh readout shots and zero physical QPU executions. The local receipt is under `private/validation/hubbard-2x2-fit-20261201T150615-2/gpu-phase3-40k-135809/`.

- [x] Use the admitted job 135809 receipt for the 40,000-walker half-timestep check. Run 12,800 steps and use 800-step windows at the same physical times. Use a 25-minute Slurm allocation and a 1,450 s worker watchdog, with the existing GPU, CPU and memory limits. *(Job 136025)* [Half-timestep commands](../../examples/selected_pairs/hybrid_qmc/README.md#hubbard-40000-walker-half-timestep-check)

Job **136025 passed the half-timestep check for the reference-fitted arm**. All ten trajectories and four signed GPU probes passed execution checks. Slurm reported exit `0:0` after **12 min 41 s** on `gpu08`. The worker took 736.41 s and peaked at **451 MiB sampled host RSS** and **520 MiB sampled GPU memory**. Slurm reported 520 MiB maximum RSS for the Python step. The job used commit `74276fb230b25fa2110efd94f35b10970d32a2fa` and the stamped `qarp4` ABI 17 build. The audit verified the input, build, source and receipt hashes, the match to job 135809, and all 30 windows from 128,000 steps.

| Hubbard arm | Steps 11201–12000 signed error / sample SD ($t$) | Steps 12001–12800 signed error / sample SD ($t$) | Mean changes from matched windows in job 135809 ($t$) | Outcome |
| --- | ---: | ---: | ---: | --- |
| Energy-selected | +0.003502 / 0.013088 | +0.004660 / 0.006672 | +0.005411 / +0.010685 | Final window only |
| Reference-fitted | +0.002708 / 0.008801 | +0.000978 / 0.004892 | +0.004615 / +0.003214 | Confirmed at both timesteps |

The fit first confirmed at **step 12,000** ($\tau t=30$). The charged time through that point was **343.09 s**, including the archived preparation charge and five trajectory prefixes. The prefixes used 75,838,172 directed coefficient requests, including 75,116,370 exact host evaluations and 721,802 cache hits. Full-horizon exact evaluations were 81,718,414 for the control and 80,073,875 for the fit. The job reused the frozen handoff and used zero new simulated or physical shots, QPU circuits or QPU submissions. At 40,000 walkers, the fit met the prespecified accuracy, spread and timestep-agreement criteria on this plaquette. Time to sustained accuracy remains unmeasured for the energy control at this budget. The local receipt is under `private/validation/hubbard-2x2-fit-20261201T150615-2/gpu-phase3-half-dt-136025/`.

#### Stretched N₂ fit admission and convergence

- [x] Audit the archived finite-shot decision and compute ideal sparse fidelities for the frozen finalists, energy control and exact-fit diagnostic. Screen the fixed reference checkpoints 8, 12, 19 and 24 for at least 0.5 percentage points of ideal gain, with zero new simulated shots and no FCI scoring. *(2026-12-02)*
- [x] Test a different CPU reference design with the frozen, refined energy control as the common starting circuit. Append up to 24 generalized single or double excitations on spatial orbitals 4–9, preserving both spin populations and at most 80 determinant amplitudes. Choose each generator by the energy gradient, and optimize its single angle using the signed Hamiltonian. At fixed checkpoints 8, 12, 19 and 24, use the existing three-pair fitter and frozen energy comparator. Screen for 0.5 percentage points of squared overlap gain with the new reference, then check signed Slater–Condon coefficients, the four-column connectivity panel and the 580-request indexed cost panel for candidates clearing that threshold. This screen uses no FCI amplitudes, shots or walker evolution. *(2026-12-02)*
- [x] Certify the overlap headroom for both reference families. Enumerate every ordered sequence of zero to three occupied-to-virtual pairs in the frozen basis and compare its support mass to the 0.5-point target above the frozen control for all eight checkpoints. *(2026-12-02)*
- [x] Train an independent stretched N₂ reference from Hartree–Fock. Use generalized singles and doubles on spatial orbitals 2–9, up to 160 sparse amplitudes and fixed checkpoints 32, 64, 96 and 128. Preserve the energy-only control, the three-pair bound and the 0.5-point ideal overlap gain and exact coefficient-cost limits. An admitted checkpoint can start a fresh, separately launched simulated-shot confirmation. Verify a distinct fit and its GPU smoke before launching any matched long panel. The comparison uses the same baseline rotations and scoring as job 135800. *(2026-12-02, CPU screen completed)*

The archived N₂ control gives **94.2134%** squared overlap with the reference. The other measured finalists give 93.6703%, 93.8376% and 92.4634% at their ideal probabilities. The separate exact-fit diagnostic reaches 94.2787%, a gain of **0.0653 percentage points** over the control. The fixed-checkpoint screen found gains of **0.2570, 0.1150, 0.0653 and 0.0667 percentage points** at checkpoints 8, 12, 19 and 24. None crossed the 0.5-point gate, so the full N₂ GPU panel remains pending a distinct admitted fit. A future campaign would need a different predeclared reference or candidate design and fresh held-out shot confirmation. [Phase 3 commands](../../examples/selected_pairs/hybrid_qmc/README.md#phase-3-experiments)

The generalized pool contained 570 signed generators and the trainer completed 24 additions. The ideal gains at checkpoints 8, 12, 19 and 24 were **0.0389, 0.0441, 0.0535 and 0.1371 percentage points**, respectively. Reference support grew from 56 to 68 determinants and the reference energy fell from −107.372509 to −107.396977 Ha across those checkpoints. The 0.5-point gate admitted zero candidates, so the independent shot campaign and matched QMC panel remain pending. The local receipt is under `private/validation/n2-generalized-reference-20261201T165242-057268969/`. [Generalized reference launcher](../../examples/selected_pairs/hybrid_qmc/README.md#stretched-n2-generalized-reference-screen)

The owner rerun (`private/validation/n2-generalized-reference-20261201T165438-098237710/`) reproduced the frozen protocol, signed amplitudes, angles and admission decision. The best checkpoint moved squared overlap with its reference from **86.7759% to 86.9130%**. Output checksums matched the rerun receipt.

The support certificate covered **9,724 ordered sequences** and **1,625 distinct structural supports**, allowing any of the 21 occupied-to-virtual pairs at every step and allowing repetitions. Cauchy–Schwarz bounds squared overlap by the normalized reference probability on each support. The audit compared exact rational support masses from the recorded amplitudes against a lower enclosure of the frozen control fidelity. The largest possible gain was bounded by **0.26420 percentage points** across the four original checkpoints and **0.37169 points** across the four generalized checkpoints. Zero sequences could reach the **0.5-point** gate for any of the eight references, even with unrestricted angle optimization. The result uses zero angle fits, FCI amplitudes, readout shots and walker steps. The certificate and replay script are under `private/validation/n2-three-pair-support-bound-qrwFl6t3/`.

The independent Hartree–Fock reference screen examined 2,044 generators and stopped after 35 additions at its 160-amplitude cap. Checkpoint 32 was the only completed checkpoint. Its energy was −107.376619 Ha, and the energy-selected control captured 92.8055% of its squared reference overlap. The support bound limited any three-pair gain to **0.0901 percentage points**. The independent shot campaign and GPU comparison remain gated. The receipt is under `private/validation/n2-phase3-independent-reference-20261201T185633-599687199/`.

The owner rerun at `private/validation/n2-phase3-independent-reference-20261201T191350-431890903/` reproduced the protocol, signed reference amplitudes and support bound. It used zero simulated shots and zero GPU steps.

#### Stretched N₂ standalone energy-selected baseline

- [x] Run the exact three-rotation energy control from the frozen manifest, verified against the completed job 135552 handoff. Keep the archived seed list (7127, 8231, 9341), 10,000 initial walkers, 4,800 steps at $\Delta\tau=0.005$ and archived windows. Use the existing bounded indexed exact coefficient provider and record work through the first sustained confirmation if the final two windows meet both 5 mHa ceilings. Use the saved FCI energy scalar for scoring after evolution. The run uses no FCI amplitudes, simulated measurement campaign or physical QPU resources. *(2026-12-02, job 135800)*

Job **135800** passed both 5 mHa ceilings in both final windows and finished with exit `0:0` after **53 min 42 s** on `gpu03`. All three trajectories completed. Recomputing the 35 energy windows from the saved signed numerators and reference populations reproduced the result. The FCI benchmark was −107.45515559775536 Ha. The final-window mean was **−107.455604724 Ha**, with **−0.449 mHa** signed error and **1.263 mHa** across-seed sample standard deviation. The preceding window had **−2.356 mHa** signed error and **0.616 mHa** sample standard deviation. The first sustained confirmation was at step **3,200** ($\tau=16$), costing **36 min 02 s** across the three trajectory prefixes including the archived 0.096 s selection charge. All subsequent windows passed.

Through confirmation, the host received 306,656,843 directed coefficient requests, including 277,375,194 structural zeros, 28,751,340 cache hits and 530,309 new exact evaluations. The full run received 462,199,977 requests, including 418,068,349 structural zeros, 43,504,871 cache hits and 626,757 new exact evaluations. Of the full-run hits, 29,196,739 reused entries from earlier trajectories. The recorded trace reconciled all 14,400 walker steps, and no readout circuits, shots or QPU submissions were issued. Sampled peaks were **814 MiB host RSS** and **522 MiB GPU memory**. Slurm reported 811 MiB maximum RSS for the Python step. The run used commit `74276fb230b25fa2110efd94f35b10970d32a2fa` and the stamped `qarp4` ABI 17 build. The frozen smoke, build, benchmark, run-source and output checksums matched. The result establishes the energy-selected classical-preparation and GPU baseline for any future matched quantum-guided comparison. The local receipt is under `private/validation/n2-hpcq-simulated-smoke-20261201T144859-2/gpu-energy-baseline-135800/`.

#### Deferred — Stretched N₂ matched reference-guided comparison

**Blocked on a qualifying fit.** The tested references did not clear the 0.5-percentage-point ideal gain screen. A different reference or preparation family can reopen this comparison.

- [ ] Admit a distinct fit through the overlap, signed-coefficient, sparsity and cost screens. Confirm it with an independent simulated-shot campaign and a GPU smoke covering both arms.
- [ ] Run the matched panel with 10,000 initial walkers, seeds 7127, 8231 and 9341, $\Delta\tau=0.005$, and 4,800 steps per seed. Start each trajectory afresh with the same shift, feedback and cache rules. Require absolute mean error and across-seed sample standard deviation at most **5 mHa** in both final archived windows. Record per-seed histories, the first sustained confirmation, native GPU and host coefficient time, cache reuse, peak memory and simulated shot cost. Charge preparation once per arm and sum the three trajectory prefixes to confirmation.

The matched panel retains the proposed ceilings of one GPU, 4 GiB sampled GPU memory, 6 GiB host memory, two CPUs and 12 hours of allocation, subject to owner approval and preflight. Across the panel, the caps are 2 billion directed requests, 220 billion indexed term-work units and 58,000 trace events. Each arm is capped at 40 million cache entries. Preserve partial evidence if a limit is reached.

### Deferred — Physical QPU replication

- [ ] When an allocation is available, freeze the provider, routed limits and calibration protocol. Replace the simulated counts with raw physical counts, verify the compiled circuit and accepted fit, and repeat the GPU screen. Charge physical preparation, compilation, calibration, execution, fitting and GPU time. Report queue time and any amortization across repeated runs.
- [ ] Assess evidence of QPU value from the physical results at the same accuracy and budget. Report a lower measured total cost or success where the classical control misses its target as a pilot observation. Confirm a repeatable advantage with a separately approved panel and uncertainty on the paired cost difference.

### Materials follow-up — Open Fermi–Hubbard plaquette

- [x] Run the CPU-only half-filled (2	imes2) pilot at $U/t=4$, starting from a Néel determinant in the $(2,2)$ sector. Compare energy-only and reference-overlap selection with up to three spin-conserving gates from the same pool of bond hops, spin exchanges and doublon transfers. Fit from sparse amplitudes and freeze the choices before ground-state scoring. *(2026-12-02)*
- [x] Confirm the cost-screened candidate with independent simulated Néel-return shots. Use 1,024 shots per arm in each of two blocks. *(2026-12-02)*
- [x] Run the [Hubbard GPU smoke](../../examples/selected_pairs/hybrid_qmc/README.md#hubbard-gpu-smoke) with the checksummed CPU pilot inputs. The host replays signed hopping and spin-exchange amplitudes against direct fermion and bond action. The GPU checks the signed effect of one positive and one negative transition per arm, then advances 10,000 walkers for 160 steps at the same seed in both arms. *(2026-12-02, job 135612)*

| Hubbard state | Variational energy in $t$ | Squared ground-state overlap | Mean off-diagonal entries per column | Median cold time for 128 requests |
| --- | ---: | ---: | ---: | ---: |
| Bare Néel | 0.0000 | 24.10% | 5.33 | 0.095 ms |
| Energy-selected | −0.8284 | 30.35% | 12.00 | 0.771 ms |
| Unrestricted reference fit | −0.4057 | 50.17% | 13.78 | 1.150 ms |
| Cost-screened reference fit | −0.1511 | 48.85% | 13.11 | 0.835 ms |

The 12-gate reference occupied 24 determinants and reached 62.64% squared ground-state overlap. The winning cost-screened fit used five determinants and gained 18.50 percentage points over energy-only selection. Screening limited mean connectivity growth to 9.26% and cold-request time growth to 8.25%, while the count needed to capture 90% of the squared off-diagonal weight fell by 7.28%. The two simultaneous 95% intervals for the simulated Néel return were 58.43–63.31% for energy-only and 75.20–79.39% for the cost-screened fit, using 4,096 simulated shots total. Independent literal bond action agreed on the signed requests within 4.45e−16 $t$, and exact rational inertia isolated the ground eigenvalue at approximately −2.102748483462 $t$. [Pilot and reproduction commands](../../examples/selected_pairs/hybrid_qmc/README.md#hubbard-cpu-pilot)

Azalea job **135612** completed in **13 s** with exit `0:0` on commit `74276fb230b25fa2110efd94f35b10970d32a2fa`, using `qarp4` (ABI 17, `src/qarpx` source stamp, native binary SHA-256 `94ccba4ad444ea29c5426d2888a80e1fb123ff1fbcfccc6a90e43719bf696f5a`). Both arms completed 160 steps with seed 7127. Native capability passed, and all four signed GPU probes agreed with their projected-numerator oracle to the recorded precision. The largest CPU signed-coefficient error was $4.44\times10^{-16}t$. All eight output checksums, four frozen-input checksums and five source hashes matched. The monitored worker took 4.66 s and peaked at 451 MiB sampled host RSS and 520 MiB sampled GPU memory. Slurm reported 438 MiB maximum RSS for the Python step. The local receipt is at `private/validation/hubbard-2x2-fit-20261201T150615-2/gpu-135612/`.

| GPU arm | Projected energy, steps 41–160 ($t$) | Error above exact ground energy ($t$) | Projected energy, steps 121–160 ($t$) | Directed requests / exact host evaluations / cache hits |
| --- | ---: | ---: | ---: | ---: |
| Energy-selected | −1.575529 | 0.527219 | −1.691087 | 165,941 / 163,910 / 2,031 |
| Cost-screened reference fit | −1.765021 | 0.337727 | −1.943343 | 164,064 / 162,126 / 1,938 |

The reference fit started at a higher variational energy and gave a projected energy $0.189492t$ closer to the exact ground energy after burn-in. Its final 40-step window still lay $0.159405t$ above the benchmark. This is a favorable early trajectory from one seed. Convergence and across-seed uncertainty need a separate matched panel. The job used 1,957,285 and 2,111,995 walker proposal attempts, respectively, with zero new readout shots, QPU circuits or QPU submissions. The 4,096 ideal simulated shots belong to the earlier CPU fit confirmation.

## Deviations log

- Owner steered the experiment to simulator-first validation on 2026-12-01. Physical execution is a deferred replication.
- The local implementation uses the existing sparse trainer, which computes up to 24 checkpoints. The gate list is fixed at checkpoint 19, and the preparation charge includes the full training trace.
- The implemented shot ledger covers the issued basis, echo and control settings. A separate error-mitigation or retry campaign needs a declared receipt extension.
- The owner approved the local Hubbard pilot on 2026-12-02. It adds `hubbard.py`, `hubbard_gpu.py` and `run_hubbard.sh` under `examples/selected_pairs/hybrid_qmc/`, with sparse-oracle and transport tests in `tests/test_algorithms/test_composite/test_hubbard_sparse_fit.py`.
- Phase 3 now includes the Hubbard matched and half-timestep panels and a CPU-only N₂ admission audit. `examples/selected_pairs/hybrid_qmc/phase3.py` contains the window scoring and audit.
- The follow-up N₂ reference screen adds `examples/selected_pairs/hybrid_qmc/n2_generalized_reference.py` and `examples/selected_pairs/hybrid_qmc/run_n2_reference_screen.sh`. The training oracle is an analytic two-determinant signed hopping problem. Any production-fit shortlist must also pass the frozen independent Slater–Condon check.
- The standalone energy-selected N₂ baseline adds `examples/selected_pairs/hybrid_qmc/n2_energy_baseline.py` and `examples/selected_pairs/hybrid_qmc/run_n2_energy_baseline.sh`. It reuses the archived signed-coefficient and ratio-of-sums oracles and the completed smoke receipt.
- The owner deferred physical QPU replication. The follow-up scripts extend the Hubbard launcher and add `examples/selected_pairs/hybrid_qmc/n2_phase3_reference.py` with `run_n2_phase3_reference.sh` for the independent CPU reference and gated simulated confirmation.
