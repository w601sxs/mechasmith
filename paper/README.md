# mechasmith: ICML 2027 paper

Working title: *Connect, Don't Place: A Verifiable Robot Description Language for Coding Agents*.

## Build

```bash
sudo apt-get install texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended latexmk
make            # main.pdf
make results    # rebuild every design and regenerate generated/*.tex (run from paper/)
make check      # fails while any \planned{...} or \note{...} is left in the text
```

On a headless machine `make results` needs an X server for the renders:
`MUJOCO_GL=glfw xvfb-run -a -s "-screen 0 1280x1024x24" make results`.

**Style files.** The official ICML 2027 author kit is vendored unchanged (`icml2027.sty`/`.bst`,
from `https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip`, sha256 `d0160e57...823905`).
ICML 2027 rules: 8 pages of main text (auto-reject above), double-blind review, and two required
unnumbered sections before the references that do not count toward the limit: an **AI Use
Statement** (`sections/ai_use.tex`) and an **Impact Statement** (`sections/impact.tex`).
Deadlines (AoE): abstract 2027-01-14, full paper 2027-01-22; OpenReview opens 2027-01-08. Check
icml.cc for changes.

## Contributing

To add an experiment or write a section, read [CONTRIBUTING.md](CONTRIBUTING.md): the results
pipeline, which script writes each table and figure, what is not in the repository, and the page
budget.

## Layout

| Path | What |
|---|---|
| `main.tex` | preamble, title, section includes |
| `sections/*.tex` | one file per section |
| `generated/` | tables and JSON written by `scripts/collect_results.py` and the experiments' `aggregate.py` scripts (see [CONTRIBUTING.md](CONTRIBUTING.md)). Never edit by hand |
| `figures/` | figures (`gallery.png` is a copy of `docs/media/gallery.png`) |
| `refs.bib` | bibliography. Verify every entry against the publisher's page before submission |

## Thesis

Coding agents fail at robot modelling because MJCF/URDF encode every body as a free pose, so
errors are silent. A language where parts can only enter through checked connections, with every
frame derived and every property reported as JSON, turns robot design into a task agents can
iterate on against verifiers.

## Positioning (literature survey, 2026-11-25)

Verdict: the paper is valid, but the novelty is the combination, not any single idea.

| Prior work | Already does | Does not do |
|---|---|---|
| Articraft (NeurIPS 2026) | agent writes Python against an SDK; harness reports floating/overlapping parts; SDK preferred over raw URDF in a user study | actuators, coordinate-free placement, joint sweeps, dynamics, MJCF; objects only |
| RoboForge (arXiv 2610.17881) | MLLM generates actuated servo robots (STEP/STL/URDF), scored by post-hoc checks | checks in the agent loop (humans fix failures); enforced connections; code not released |
| ArtiCAD, AssemCAD (arXiv 2026) | connector/mate-based placement of LLM-generated CAD assemblies | actuators, mass, simulation |
| Articulate-Anything, Real2Code, URDF-Anything | articulation as code / URDF prediction | actuated robots, dynamics checks |
| RoboMorph, Text2Robot, Debate2Create | LLM robot design inside templates | open-ended design language |
| Exarchos 2021, Campanaro 2024 | smooth kinematic/dynamic perturbation of policies | discrete authoring faults evaluated on the correct model |

Do **not** claim: first to have agents write articulated assets as code, first with verifier
feedback, first connection-based placement, or first evidence that an SDK beats raw URDF.

Claim: actuated robots built only through checked connections with every frame derived; joint
sweeps and stand/hover/payload tests in the agent loop; the first controlled, objectively scored
interface benchmark for actuated robots (extending Articraft's SDK-vs-URDF finding); the first
study of discrete authoring faults on learned policies.

## Claims and evidence

Every claim below has been run; the paper's numbers come from `generated/`.

| Claim | Evidence | Where |
|---|---|---|
| The language expresses real robots faithfully | 6 rebuilt robots: every joint axis within 0.7 mm of the reference's, mass within 6.2 % | Q1, Table 1 |
| Agents build valid robots more often with mechasmith | 270 runs (10 tasks × 9 conditions × 3 seeds): 20/21 solved with `basic` feedback vs 10/21 MJCF, 12/21 code CAD | Q2, `experiments/q2` |
| Feedback alone does not explain the gain | raw MJCF and code CAD reach mechasmith's level only with the independent checker as a tool | Q2 `checker` conditions |
| Structured SDKs close most of the gap | Articraft SDK 18/21 (`basic`), 20/21 (`native`); on 45 Articraft-10K prompts 87 vs 84 of 90 after `asm.slide` | Q2, `experiments/a10k` |
| Authoring faults corrupt policies silently | 96 Microduck runs (15 faults × 2 DR settings × 3 seeds, plus clean) and 12 Go2 runs | Q3, `experiments/q3` |
| Models are usable for learning unedited | Microduck training curves, 3 seeds with and without DR | Q4, Fig. in the appendix |

## What was run against the original plan

The protocol was scaled down from the first plan. What the paper did instead, and what was not done:

| Planned | Done | Status |
|---|---|---|
| Rebuild, Specify and Repair tasks, 30+ robots | 5 rebuild, 2 specify, 3 held-out rebuild tasks; plus 45 Articraft-10K prompts | **Repair tasks not run** |
| Conditions A, A+, B (CadQuery + render feedback), C (Articraft), D, D- (ablations) | raw MJCF, code CAD (build123d), mechasmith, Articraft SDK × `basic`/`checker`/`report`/`native` | code CAD got build-and-load feedback, not renders; **ablations not run** |
| 2+ agent models, bootstrap CIs | one model (Claude Opus 5.5), Fisher's exact tests | **second model not run**; stated as a limitation |
| Q3 on Go2 and Microduck, incl. interpenetration | Microduck: 5 faults × 3 severities, ± DR; Go2: 3 most severe faults, no DR | interpenetration not injected (training collides with the floor only; explained in the Q3 appendix) |

## Next steps

- [x] Write the independent checker (and calibrate it on Menagerie).
- [x] Assemble the Q2 task set and harness (`experiments/q2`; oracle-checked).
- [x] Run a pilot to size the budget (`experiments/q2/runs_pilot`).
- [x] Axis-error columns in `collect_results.py`.
- [x] Figure 2: snippet, `AttachmentError`, report fragment.
- [x] Formal statement of the connectivity invariant (proof in the appendix).
- [x] RL curves and seeds for Q4.
- [x] Verify the bibliography entries (`refs.bib`, checked 2026-11-28).
- [x] Write the fault injector and run Q3.
- [x] Cut the main text to 8 pages.
- [ ] Confirm Articraft's NeurIPS 2026 track and proceedings (one source only), and the other
      single-source venues named at the top of `refs.bib`.
- [x] Switch to the ICML 2027 style files; add the required AI Use Statement (check its wording).
- [ ] Decide whether "mechasmith", public on PyPI and GitHub, needs renaming for double-blind review.
- [ ] Optional, for reviewers: a second agent model on Q2; Repair tasks.
