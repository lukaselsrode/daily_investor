# Daily Investor: Evolution workbench

**Local retrospective training only.** This is an opt-in research path. It never runs approval, writes `cfg`, certifies a strategy, or submits orders. The old CLI and explicitly requested legacy Make targets remain separate; their pre-existing behavior is not a research sandbox.

## One setup, two search methods

In `make auto-tune` press **1** for Standard, **2** for Genetic Quick, or **3** to select another genetic preset. Use the arrows and Enter to edit, **P** to review, Esc to back out. In `make ui`, use **Validation → Tune** or **Operations → Run Control → Auto-Tune**. Pick Standard or Genetic, then **Review plan**. Review does not simulate anything. A separate confirmation starts a background worker. Check Activity in the GUI, or Standard results / Watch a running search in the terminal. The GUI can load terminal presets; use the terminal for detailed archive and genome editing.

Both screens and the CLI call `research.evolution.service.api`. `choices` owns labels and defaults; `workspace` selects eligible registered calendars and runs the existing Standard tuner. `planning` builds Genetic manifests. **Maximum eligible history** ranks complete registered training snapshots by session count, then symbol count, latest permitted end and preference for `corrected`. It does not combine panels, fetch updates, use a smaller universe for speed or extend into excluded dates. An explicit dataset or date restriction is respected. Inspect the dates before starting. Input changes require a new review. Search effort changes how much work is done, not the history length.

- **Standard** optimizes one parameter group under Sharpe and Calmar. The chronological comparison slice helps choose the result; it is not untouched validation. The research route passes the same panel to subsequent checks. Insufficient history cannot clear those checks. Search effort is not a hard simulator-call cap. Logs and results live in `standard/<id>` under the data home.
- **Genetic** searches the chosen training panel with penalized active objectives. Use the call limit for a hard budget across **all** arms and seeds. Changing generations or seeds does not raise this cap. If the pre-retry forecast exceeds it, reduce the schedule, review a larger cap or explicitly accept a partial run (type `PARTIAL`, check the GUI box or use `run --allow-partial`). This never raises the limit. Retries and the wall clock can still cut a run short. To change an exhausted budget, clone the campaign; resume cannot refill it. `TUNE_DAYS` is for `make tune`, not this workspace. Setup, archive and replay details follow below. Results from the two methods are not directly comparable scores.

```sh
make auto-tune ARGS="datasets"
make auto-tune ARGS="standard --effort test"  # preview; use the printed signed command to start
make auto-tune ARGS="standard-status"
make auto-tune ARGS="plan --preset quick --dataset max"
```

## Launch

Use the repository environment (including Textual, declared in `pyproject.toml`). From the checkout root:

```sh
make auto-tune
make auto-tune ARGS="plan --preset quick"
make auto-tune ARGS="run --preset quick --id my-first --headless --detach"
make auto-tune ARGS="attach --id my-first"
make auto-tune ARGS="browser --id my-first"
make auto-tune ARGS="replay --id my-first"
```

Bare Make on a terminal opens the workbench. Piped/noninteractive bare Make prints help. `ARGS="--help"` and `ARGS="plan --help"` describe headless routing. `AUTO_DAYS=90 RESEARCH_ONLY=1` is an **explicit legacy** Make invocation instead of `ARGS`; do not mix them. `attach` returns a snapshot, `browser` gives a loopback observer URL; neither runs simulations. `replay` writes a self-contained local HTML snapshot. Trials are independent of the UI. `resume --id my-first --detach` is for an interrupted **unchanged** manifest, not a request for more budget. Check `campaigns/<id>/worker.log` on failure. Clone under a fresh ID to change a campaign. Do not delete locks or bypass drift checks.

**First use on a new machine.** The archive defaults to `~/.local/share/daily-investor/evolution` (override with `DI_EVOLUTION_HOME`). No research worktree is required. Datasets are not in Git. Supply a trusted, training-only `tuning.genetic.snapshot` directory containing `panel.json` and its arrays:

```sh
PYTHONPATH=src .venv/bin/python scripts/evolution_dataset.py /path/to/training-prefix --name corrected
make auto-tune ARGS="home"
make auto-tune ARGS="fields"
```

### Rebuild a panel from an older version

When a new version needs a field that a saved panel lacks, `datasets`, `plan`, `run` and Standard refuse that panel before any work starts, and `max` passes over it. An old panel cannot be converted: the missing data was never in it. Build a new one, from the checkout root:

```sh
PYTHONPATH=src .venv/bin/python scripts/evolution_dataset.py --rebuild corrected --name rebuilt
make auto-tune ARGS="plan --preset quick --dataset max"
```

- **Kept:** first and last session. The old folder is only read for its dates and never changed; delete it yourself when you no longer need it.
- **Not kept:** everything else. Universe, prices and factors are computed again from the local cache in `data/fmp_cache_adj` with the current code and config, so scores on the two panels are not comparable. The VIX series may be topped up with one request; nothing else is downloaded.
- **Cost:** about 8 minutes, 5 GB of memory and 1 GB of disk for 909 sessions and 7,544 symbols (one measured run). No simulations.
- **Since D31** panels carry price levels for the exit rules. Some levels are read from ex-dates after the day, also after the panel's last session. Do not call such a panel free of later data.
- **The recorded V4 training panel** cannot be converted or registered either. `--rebuild /path/to/training-prefix` gives a new panel over its dates, not the same panel. V4 scores stay readable as history and cannot be reproduced with this version.

**An unfinished search on an old panel cannot be resumed here**, whatever its budget: `resume` needs the exact code, config and runtime that started it. To finish it, go back to that exact checkout, uncommitted edits included. Its results so far stay readable (`attach`, `replay`, `browser`, `archive`); `validation` and `interactions` on it are refused. To go on with this version, start a new search with the same settings on the new panel. It begins at zero calls:

```sh
make auto-tune ARGS="plan --clone OLD_ID --id NEW_ID --dataset rebuilt"
```

Registration does not download or turn today's universe into point-in-time history. Requires full liquid SPY training data, daily PIT masks and factors, VIX coverage, ordered sessions and the snapshot schema. Maximum date **2025-06-04**. Use `--dataset NAME --start YYYY-MM-DD --end YYYY-MM-DD` for a registered panel and actual session boundaries; allow at least 201 sessions including warm-up. `corrected` on the acceptance machine has 909 sessions, 2021-10-20 through 2025-06-04, 7,544 symbols. The first 200 sessions lack prior 200DMA history. Do not characterize the history as independent confirmation or as complete proof of point-in-time fundamentals. The inspected 2025-06-05 through 2026-12-23 interval is not an untouched holdout.

## Operator workflow

1. Choose **Genetic Archive**. `/` filters (e.g. `uid:archipelago-v4/F/42/B27`); Space toggles a selection. G adds selected genomes to Generation 0. X clears the persistent basket after confirmation. Pick by individual UID rather than ambiguous genome when provenance matters.
2. Use the wizard arrows or 1–8; Enter edits. Select a preset, seeds, population, mutation, placement and budget. Set fields to evolve, narrower bounds, freeze or a pin. The parameter registry lists dependencies, incumbent and simulator vs live support. Three of the six historical genes are still searched (quality floor, momentum floor, profit downgrade); five additional fields default to frozen. **The absolute floor, its switch, cap, selection mode and percentile are simulator-only and frozen.** Recorded strategies load only at today's values of these. To add a field, verify the native domain and both consumers, register it in `seed_domain.py`, test activity, masking and bounds, and respect operator freezes. Never add fees, cash routing or safety switches as strategy genes.
3. Add YAML overrides or full files against this checkout's baseline. Try `docs/evolution/founders/`. Check out-of-domain differences; reject or explicitly project rather than assuming a full configuration was retained. Do not import secrets. An exact genome can appear in more than one ancestry. Generation-zero variants are designed before scoring to make exact preview possible, but all originals are evaluated or verified from the exact cache **before variant scoring**. The variant's link to its original is not an ordinary later-generation crossover.
4. P previews the resolved founders, warnings, cap, proposal and retry estimates, and a headless reproduction command. S saves settings. For a reusable preset keep the ID blank. Confirm launch only after reviewing; changes to a signed preview require another review. Browse, preview and attach consume zero calls. In the dashboard: 1–6 panels, Enter inspect, Space pause observation, `[`/`]` step, L follow, N/P switch run, O browser, Esc detach. An exited observer is not a stopped optimizer.
5. Check the archive, not just the best training return. Inspect the full two-parent graph and source links. Sharing a founding ancestor is not proof of retaining that founder’s parameters or trades.

```sh
make auto-tune ARGS="plan --preset balanced"
make auto-tune ARGS="plan --preset manual --founders-dir docs/evolution/founders --seeds 314,2718"
make auto-tune ARGS="archive survivors --campaign bridge-one"
make auto-tune ARGS="plan --preset continuity --from-basket"
make auto-tune ARGS="plan --clone bridge-two --id bridge-repeat"
make auto-tune ARGS="compare --ids bridge-one/F/314/B06,bridge-two/F/1618/B01"
make auto-tune ARGS="tree --uid bridge-two/F/1618/B01"
make auto-tune ARGS="validation --id bridge-one"
make auto-tune ARGS="interactions --uid archipelago-v4/E/7/C25 --budget 0"
make auto-tune ARGS="export --uid bridge-one/F/314/B06"
```

The examples using existing IDs require the corresponding records. A positive interaction budget authorizes separate scoring; zero plans only. `export` writes full and diff YAML, genome, comparison, README and ancestry into a new research directory. The full file forces `auto_approve` and `ui.allow_config_writes` off. Review the baseline before interpreting an old projection.

## Architecture and guarantees

`cli.evolution` and the `cli.evo_*` Textual screens call `research.evolution.service.api`. `planning` seals the baseline, sources, historical selection criteria, eligible domain, dataset, simulation environment, operator options, seeds, founders and budget. `seeding` and `seed_*` handle typed import, conditional identity, deterministic allocations and island slots. `engine` and the shared V4 primitives implement local constrained NSGA-II, crowding and optional synchronous ring exchange. Quick uses F/42, 3 × 8 residents, 12 offspring × 8 rounds, two workers, migration at 2/4/6. Balanced matches D and F on seeds 42,7,21,99. Continuity, manual, experimental and custom are editable; the optimizer is not a general editor for arbitrary objectives or network topologies.

`runner` owns dispatch, budget reservations, local caches and deterministic checkpoints. `worker` runs in spawned processes with scoped decision overrides on main's accounting path. Fitness maximizes penalized active Sharpe and Calmar. Portfolio advantage in bp is a separate paired measurement. `visual` reads the journal, not the optimizer. `campaigns/<id>/manifest.json` and `ledger.sqlite` are the recoverable history. Status distinguishes prepared manifests, outstanding work and recorded results. A reservation without a confirmed return is not proof of a completed simulation.

`archive*` stores identities distinct from individuals, relationships, membership and measurements. A copied migrant keeps its birth ID. An import creates a new UID with a source edge. A new measurement never rewrites an older context. V2–V4 scores cannot seed V5 cache. A V5 hit requires matching effective identity and evaluation context, including panel, dates, baseline, config/ratios, code fingerprint (including Git HEAD), runtime, routing and scoring. Even a documentation commit can invalidate reuse. A new score does not reset prior knowledge. Historical selection and unknown manual provenance limit inference. The validation screen reports calendar sufficiency and blocks certification; it does not relax the original judges. No production selection uses these results.

## Import, backup, recovery

Use closed, trusted source directories; do not remove WALs or work against a live external writer. Historical rows are imported idempotently and missing facts remain unknown. Source directories are only needed at import.

```sh
make auto-tune ARGS="archive import --version v4 --path /path/to/archipelago-v4"
make auto-tune ARGS="archive import --version v3 --path /path/to/finalist-audit"
make auto-tune ARGS="archive import --version v2 --path /path/to/sweep-ladder-v2"
make auto-tune ARGS="archive storage"
make auto-tune ARGS="archive backup --path /path/to/new-backup.sqlite"
DI_EVOLUTION_HOME=/path/to/empty-home make auto-tune ARGS="archive restore --path /path/to/new-backup.sqlite"
DI_EVOLUTION_HOME=/path/to/empty-home make auto-tune ARGS="archive storage"
make auto-tune ARGS="archive cleanup"
```

Archive schema v1 uses SQLite backup, integrity checks and no overwrite. Restore only to an empty destination. Compare counts and inspect known families before switching homes. The database backup does **not** include datasets, presets, campaign journals, interactions, trees or exports: quiesce writers and back those up separately for a complete migration. Frozen paths and code fingerprints must still resolve for resume. Unknown schema versions fail closed: keep the previous checkout and snapshot until an explicit converter exists; never change `user_version` by hand. Cleanup previews eligible bulky traces; only `--apply` prunes. Preserve favorites, retained evidence and lineage metadata. Back up before pruning.