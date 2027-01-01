# V5 acceptance record

Base `7f994c7` (main). Real acceptance runs at `b19c1e0` before the final test/documentation commit. The V4 research branch is not the production base. The workbench reuses its genetic primitives but preserves main's current simulator and cash routing. No configuration, judge, approval, scheduled task or broker changes are required.

## What ran

Real, offline training on the 909-session corrected prefix; no external price fetch or holdout scoring. A closed V4 campaign imported 3,840 individuals (2,404 measured configurations; 710 surviving birth IDs; 84 Pareto members). Reimport added zero. V2 and V3 supplied 5,772 and 39 legacy observations, not invented ancestral records. After the two campaigns the store held 9,735 individuals, 8,199 genomes and 5,832 edges. Backup and fresh-home restore reproduced these counts and an import link. The archive is not a collection of independent discoveries.

`make auto-tune` was run in a real terminal. In the archive, two V4 survivors were selected by UID, then combined with the example YAML strategies. A reusable `bridge-mix` preset was saved, reloaded, previewed and launched with a fresh ID. Per seed: 1 incumbent + 2 archive + 2 manual + 2 variants + 5 broad. Arm F; three islands of four, six children per round, pin `exit_decision.positive_pnl_exit_downgrade=true`, evolve `candidate_selection.use_absolute_score_floor`. Both switch states were observed for each seed and every candidate honored the pin. The TUI showed the live population at sequence 53; after detaching, headless attach observed the same campaign running at sequence 103. The browser and terminal read the same campaign. The two survivors for the second run were selected in the TUI, then the service launched a clone with those basket entries, new seed, two rounds, no YAML files, and 26-call ceiling. Per seed: 1 incumbent + 2 archive + 2 variants + 7 broad.

| Campaign | Seeds | Rounds | Slots | Calls incl. reference | Reference calls | Archive hits | Failures | Elapsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bridge-one | 314, 2718 | 3 | 60 | 51 | 1 | 0 | 0 | 24.46 s |
| bridge-two | 1618 | 2 | 24 | 19 | 0 | 4 | 0 | 7.16 s |

These rows count the two campaigns only, not the separate V4 study, V5 factorial or baseline smoke. The read-only acceptance check matched every birth and score to its archive record, all founding identities to the manifest, switch coverage to pins, and distinct survivors to frame membership. Seed 314 and 2718 each finished with nine distinct survivors in twelve seats after migration, but only six and five exact holdings patterns respectively. Seed 1618 finished with twelve distinct survivors and nine patterns. There is no inference of optimizer superiority from these tests.

**Family example.** V4 F/42/B27 was remeasured as bridge-one F/314/B01 (+92.32 bp). Its child B06 changed the candidate cap from 9 to 10. Holdings Jaccard overlap with B01 was 93.54%, and the paired portfolio result was +113.06 bp. At generation 2 B06 was copied from B to C, replacing C03. In bridge-two F/1618 it became B01 with a different UID but the same effective identity and score. Its crossover child B05 with B04 held a materially different set (38.37% overlap with B01) and returned −5.08 bp relative to the incumbent. A lineage is not a guaranteed advantage. The other warm founder, bridge-one F/2718/B10, became bridge-two F/1618/C01. Both exact hits were verified on genome, context, holdings, objectives and return. Research export of bridge-one B06 had both write and auto-approval flags disabled.

## Interactions, in portfolio basis points

The four F trajectories used 40 distinct subset configurations, 11 already measured. All 29 gaps were evaluated with the separate pinned V4 budget. Adding E/7/C25 yields 43 distinct configurations, 14 previously measured, still 29 gaps. All are retrospective, not unseen validation. Highest order means the inclusion–exclusion term for the entire set. Nonadditivity means the combined improvement minus the sum of singleton improvements; for more than two interventions it includes lower-order interactions.

| V4 individual | Subsets | Combined | Above best singleton | Highest order | Nonadditivity |
|---|---:|---:|---:|---:|---:|
| E/7/C25 | 4 | 114.33 | 21.00 | 17.16 | 17.16 |
| F/21/C39 | 4 | 101.46 | 85.52 | 165.69 | 165.69 |
| F/42/B27 | 16 | 199.94 | 167.44 | 0.00 | 278.90 |
| F/7/B23 | 16 | 391.27 | −13.55 | −21.36 | 51.08 |
| F/99/B39 | 8 | 139.28 | 45.95 | 0.03 | 47.22 |

**Context check:** cap 11 and momentum 0.1349831834102038 gave +93.33 and +3.84 bp separately under V4. The combined +114.33 bp implies +17.16 bp interaction. A separate four-call V5 run on main's accounting path produced +36.84, +7.47 and +40.58 bp, or **−3.73 bp interaction**. This is a different evaluation context, not a failure to reproduce V4. It does not isolate a single causal accounting change. Do not import historical fitness as a current score. Before expanding the search, isolate the difference with paired cash, fill and position ledgers for these same four configurations, then restrict any live-parity claim to verified strategy fields.

## Reproduction

Example commands assume the historical import and `corrected` snapshot described in README. Use new IDs; exact replay of measurements requires the same environment and baseline. The archive UID shown here is an individual, not a genome. Run in a clean research home when intentionally reproducing initial cache conditions.

```sh
make auto-tune ARGS="plan --preset bridge-mix --id example-one"
# For a store without this user preset, after historical import:
PYTHONPATH=src .venv/bin/python -m cli.evolution plan --id example-one --arms F --seeds 314,2718 --islands 3 --capacity 4 --rounds 3 --batch 6 --limit 64 --from-archive archipelago-v4/F/42/B27,archipelago-v4/F/21/C39 --founders-dir docs/evolution/founders --fields '{"exit_decision.positive_pnl_exit_downgrade":true}'
# Use the signed run command printed by plan. Once that run completes:
PYTHONPATH=src .venv/bin/python -m cli.evolution plan --id example-two --arms F --seeds 1618 --islands 3 --capacity 4 --rounds 2 --batch 6 --limit 26 --from-archive example-one/F/314/B06,example-one/F/2718/B10 --fields '{"exit_decision.positive_pnl_exit_downgrade":true}'
make auto-tune ARGS="interactions --uid archipelago-v4/E/7/C25 --budget 4"
# Optional frozen historical analysis; --plan alone is read-only.
PYTHONPATH=src .venv/bin/python scripts/v5_subsets.py "$V4_LEDGER_DIR" --plan
PYTHONPATH="$V4_CHECKOUT/src:src" .venv/bin/python scripts/v5_subsets.py "$V4_LEDGER_DIR" --execute --budget 29 --output "$NEW_EMPTY_OUTPUT_PATH"
```

The attached `verify_acceptance.py` is an evidence-specific, zero-simulation check for the two **original** IDs in the populated store. Run it with `PYTHONPATH=src .venv/bin/python /path/to/verify_acceptance.py`. The retimed terminal recording contains actual tmux snapshots, not a continuous session. Chromium opened both generated replays and the cross-campaign tree, stepped generations and reached the first exchange, with no external requests or page errors at desktop and 390 px mobile width.

## Gates and scope

`make test`: **2,587 passed, 17 skipped, 104 warnings**. `PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_evo*.py tests/test_genetic*.py tests/test_v4*.py`: **253 passed**. `make hygiene`: four contracts kept; existing deprecated import-linter option warning. The tests include restart, ordering, archive/provenance and deterministic fixtures. A stubbed launcher with no PID or writer is correctly `prepared`, not `starting`.

These are product acceptance tests, not a claim every combination of terminal, platform and operator was exercised. Supported inputs are intentionally narrower than an arbitrary optimizer: current training only; no fresh validation engine, custom objective plug-ins, arbitrary topology or automatic approval. The historical evidence is read-only. Deployment, real-money usage and promotion are out of scope.

## Shared Auto-tune interface follow-up

Both Streamlit entry points were exercised with AppTest. Previews matched service signatures, and changing a generation count removed the prior confirmation. The CLI previews for both methods resolved identical panel metadata. Actual terminal captures show the 80×24 home, Standard setup, review, confirmation and Genetic review. The confirmation was cancelled in the recording. A regression test checks that the Standard review actually exposes the launch action.

- Standard: `std-20270101-043904-1622ed`, CLI entry-filter small check during integration. All 909 sessions accounted for, 636 search / 273 comparison. Candidate and incumbent both recorded −4.04% excess vs SPY on comparison (rounded); gates failed. No application. The final code additionally checks for insufficient evidence at later gates, not reached in this run.
- Genetic: `shared-ui-check`, real GUI launch through AppTest. Quick with seed 42, one generation, 40-call ceiling. CLI attached while running and after completion. 36 slots, 34 calls including one reference, 3 cache hits, zero failures. Operational check, not a performance comparison.
- Final gates: 61 focused tests passed; `make test` 2,591 passed, 17 skipped, 104 warnings; hygiene passed. The original acceptance results above refer to the prior revision, not additional tests to sum with these.
