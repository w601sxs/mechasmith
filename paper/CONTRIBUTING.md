# Adding an experiment or a section to the paper

Read [README.md](README.md) first (thesis, positioning, claims and what was run), then
[experiments/README.md](experiments/README.md) and the README of the experiment you build on.

## The pipeline

Every number in the paper comes from a committed file, through a script:

```
experiments/<name>/<runner>.py  ->  experiments/<name>/results/*.json   (one file per run, committed)
experiments/<name>/aggregate.py ->  generated/<name>.json + generated/table_<name>.tex
sections/*.tex                  ->  \input{generated/table_<name>} and numbers quoted from the JSON
```

Rules:

- **Never edit `generated/` by hand.** Each file says which script wrote it. Rerun the script.
- **Commit per-run results, not just aggregates.** Large workspaces (agent transcripts, policies,
  build folders) stay out of git; commit a compact JSON per run (scores, tokens, turns, seed), so
  a fresh clone can rerun `aggregate.py` and get identical tables. `a10k/aggregate.py` shows how
  to snapshot from a workspace when it is present and fall back to the snapshot when it is not.
- **An aggregate must not write a partial table.** If its inputs are missing, exit with an error.
- **Numbers in the text are copied from `generated/*.json`.** After changing results, grep the
  sections for the old numbers (abstract, introduction and discussion repeat the headline ones).

## Where each table and figure comes from

| Output | Script | Inputs (committed unless noted) |
|---|---|---|
| `table_designs.tex`, `results.json` | `scripts/collect_results.py` (`make results`) | builds of every design |
| `table_calibrate.tex` | `experiments/checker/calibrate.py --table` | MuJoCo Menagerie checkout (not included) |
| `table_detect.tex`, `detect.json` | `experiments/checker/detect.py` | built designs |
| `table_mutate.tex`, `mutate.json` | `experiments/checker/mutate.py` (`--redo-flips` re-runs only the flips an old version wrote as invalid Python) | design sources |
| `table_q2.tex`, `table_q2_heldout.tex`, `q2.json` | `experiments/q2/aggregate.py` | `q2/results/*.json` |
| `table_a10k_audit.tex`, `table_a10k_q2.tex`, `a10k*.json` | `experiments/a10k/aggregate.py` | `a10k/results`, `a10k/published`, `a10k/runs.json` |
| `table_q2_sensitivity.tex`, `q2_sensitivity.json` | `experiments/q2/sensitivity.py` | `q2/runs_grid` (untracked), else `q2/sensitivity_runs.json` |
| `table_intent.tex`, `intent.json` | `experiments/q2/aggregate_intent.py` | `q2/results/intent_*.json` (refreshed from `q2/runs_grid` when present) |
| `table_taxonomy.tex`, `taxonomy.json` | `experiments/taxonomy/taxonomy.py` | `q2/results`, `a10k/runs.json`, `taxonomy/foot_offsets.json`, `generated/q3.json` |
| `a10k_audit_ours.json` | `experiments/a10k/audit_ours.py` | `build/<design>/robot.xml` (build every design first) |
| `table_q3*.tex`, `q3*.json` | `experiments/q3/aggregate.py` | `q3/results`, `q3/results_go2` |
| `table_q3_d.tex`, `q3_d.json` | `experiments/q3/aggregate_d.py` | `q3/results_d`, `q3/results_go2_d` (knee patterns agents made, `faults.GO2_AGENT`, `MICRODUCK_AGENT`; jobs via `scale_train_d.sh`) |
| `table_q3_c.tex`, `q3_c.json` | `experiments/q3/aggregate_c.py` | `q3/results_c`, `q3/results_go2_c`, `q3/results_so101` (models from `q3/models_c.py`; jobs via `scale_train_c.sh`, `scale_train_so101.sh`) |
| `table_models.tex`, `table_hard.tex`, `models.json` | `experiments/q2/aggregate_models.py` | `q2/results_models/` (refreshed from `q2/runs_models/` and the `hard_` runs in `q2/runs_grid/` when present; tasks from `make_hard_tasks.py`, runs from `grid_models.sh`) |
| `table_repair.tex`, `repair.json` | `experiments/q2/aggregate_models.py` | `q2/results_repair/` (tasks from `make_repair_tasks.py`, runs from `grid_repair.sh`; `PREFIX=repairnh` for the no-hint setting) |
| `table_vlm.tex`, `vlm.json` | `experiments/q2/vlm_baseline.py aggregate` | `q2/results_vlm/` (sheets from `vlm_baseline.py render`, untracked) |
| `q2/audit_flags.json` (cited in the appendix) | `experiments/q2/audit_flags.py`, verdicts written by hand | DeepSeek runs in `q2/runs_models/` (untracked) |
| `figures/q4_curves.pdf`, `q4.json` | `experiments/q3/curves.py` | `q3/curves/*.json` |
| `figures/teaser.pdf`, `figures/q2_examples.pdf` | `scripts/fig_agents.py` (`LIB_NAME=mechasmith` for the de-anonymized labels; default `AnonLib`) | `q2/runs_grid/` (**not in git**) |
| `figures/gallery.png` | copy of `docs/media/gallery.png` | |

Not in the repository: the Q2 agent workspaces (`q2/runs*/`: transcripts, the designs the agents
wrote, renders), the Q3 policies, and the Articraft checkout and Articraft-10K dataset used by
`a10k/audit.py`. Anything that needs them (a new analysis of the agents' transcripts, rescoring
the agents' designs with a new check, redrawing the Q2 figures) needs a rerun or a copy from the
authors.

## Adding an experiment

1. Make `experiments/<name>/` with a README (question, how to run, cost), a runner that writes
   one JSON per run to `results/`, and an `aggregate.py` that writes `generated/`. Copy the
   closest existing one: `q2/` for agent runs, `q3/` for training runs, `checker/` for CPU checks.
2. Make it resumable (skip runs whose result exists) and give it a `--smoke` or `--oracle` mode
   that checks the pipeline cheaply. Q2's `--oracle` runs without API calls; Q3's `--smoke` runs on
   CPU in about 5 minutes.
3. Model access: `q2/run.py` uses the Anthropic Messages API (`ANTHROPIC_API_KEY`, or a gateway via
   `ANTHROPIC_BASE_URL`) for Claude models, and an OpenAI-compatible chat-completions endpoint at
   the same gateway's `/v1` for any model named `provider/model` (e.g. `azure/gpt-6.2-sol`). Record the model, effort and settings in each result, as `run.py` does.
4. GPUs: `q3/run_q3_job.sh` runs on any GPU machine. The `scale_train*.sh` wrappers are for Scale
   Train only.
5. Add the claim and its evidence to the table in [README.md](README.md), and the new aggregate
   to the table above.

## Writing a section

- **Page budget.** ICML allows 8 pages of main text; references, the AI Use and Impact statements
  and the appendix are free. The main text currently ends on the last line of page 8, so anything added
  to it needs an equal cut elsewhere. Put details, full tables and secondary results in
  `sections/appendix.tex` and leave a sentence and a `\cref` in the main text.
- **Checking the length.** The main text is followed directly by the AI Use Statement, then the
  Impact Statement (neither counts). Build, then check that the AI Use Statement starts on page 8 or
  9: `pdftotext -f 10 -l 10 main.pdf - | grep -c "AI Use Statement"` must print 0, and so must
  pages 1-7. The tectonic build sets Times (TeX Gyre Termes) in `main.tex`; without it the body
  falls back to Latin Modern, which is wider and gives a wrong page count. ICML 2027 auto-rejects
  papers whose main text runs past 8 pages.
- **Draft markers.** Use `\planned{...}` for a claim whose experiment has not run and `\note{...}`
  for a reviewer note. `make check` fails while any remain; none may be left at submission.
- **Claims.** Stay within the positioning table in [README.md](README.md): no "first" claims it
  lists as already done by others. State the number, the denominator and the test (Fisher's exact
  test for solve rates); say what was not run.
- **Style.** Plain declarative sentences, numbers with units, one term per concept (use the
  names in the existing sections: "connection", "report", "checker", "condition"). Use `\ms{}`
  for the library's name and `\code{}` for identifiers. Cross-reference with `\cref`.
- **Build:** `tectonic -X compile main.tex`, or `make` with TeX Live. Check the log for undefined
  references and overfull boxes before committing.
