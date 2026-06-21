# AdaptiveModularity — Revision Handoff (self-contained)

**Purpose.** This file is a complete, self-contained handoff so a fresh agent/session can continue the
journal-revision work without the prior chat history. It records: what the project is, the journey
(original paper → reviewer → now), every output and its status, which reviewer recommendations we
followed / softened / skipped, key decisions, an assessment of where the paper is heading, and what's
left. Companion file: `experiments/results/WRITING_SKELETON.md` (paragraph-level writing plan).

Last updated: 2026-06-20.

## Progress log (kept current as we hit milestones)
- 2026-06-20: Empirical suite complete (normalized obs, 5 seeds, single-floor + 8-floor); all result
  figures/tables/renders regenerated; `WRITING_SKELETON.md` written; this handoff created.
- 2026-06-20: **Figure consistency + documentation pass DONE.** (a) Greedy removed everywhere.
  (b) 8-floor kept FOCUSED = 3 conditions (md_penalty, disc_penalty, disc_mask), NO random, NO
  disc_none (user decision; documented as scope, not inconsistency). (c) Single-floor = full 4-condition
  ablation + random. (d) Random-core renders regenerated from a 500k model (consistent with the core
  figure; saved at `experiments/results/models_render/randomcore_masking_500k.zip`). (e) Settings
  footnote auto-added to every figure (env, seeds, timesteps). (f) `--no_baseline` flag added for the
  8-floor figures. (g) **Paper-style 8-floor renders** (isometric + floor-by-floor collage + exploded,
  thesis Fig 19-20 approach) in `samples/mf_masking_floors/` and `mf_penalty_floors/`. (h) Stale
  pre-normalization renders removed. (i) **`experiments/results/FIGURES.md`** written = systematic
  per-figure documentation (settings + ready captions + message).
- 2026-06-20: **CA diagram + prior-work table DONE.** Fig 1 = `experiments/results/figures/fig_ca_rules.png`
  (von Neumann neighbourhood + availability rules; script `experiments/make_ca_diagram.py`). Table 1 =
  `experiments/results/prior_work_table.md` (RL vs CA/WFC/EA/GAN + "how this work differs" paragraph).
- 2026-06-21: **Critical figure/render quality pass.** Audited the *actual* outputs (not the handoff's
  description). Findings + fixes: (a) **All building renders were debug output** (titles `Ep|St|R|CumR`,
  16-colour `unit_id%16` patchwork, isometric stats-boxes) — replaced by a clean renderer
  `experiments/render_clean.py` (re-rolls the trained models, renders representative=median rollouts; NO
  debug title; annotates step · built-up · hall/fill · **compactness**; user kept the ORIGINAL unit
  palette). (b) **Stale-model trap found:** `experiments/results/models/` holds pre-final-run checkpoints
  (15:01) that do NOT reproduce the CSVs; the real models are in the `*_par/` dirs (19:xx) and reproduce
  built-up exactly (mask 74.6 vs CSV 74.4, etc.). render_clean loads from `*_par/`. (c) `fig3` rebuilt as
  a legible **2×2** (built-up, hall, compactness, isolated-single-cell %); the redundant valid-action bar
  was dropped (it is Fig 4 and is ≈99% by construction). (d) Footnote "501k"→**"500k"**. (e) `fig1` title
  made honest ("Masking guarantees valid actions; penalties never learn them"). (f) Removed the
  uninformative exploded + duplicate-root isometrics. (g) `FIGURES.md` rewritten to match reality, incl. a
  **compactness caveat** (env-driven; inverts at 8 floors: masking 0.68 < penalty 0.76). Tests still pass
  (6/6). The honest 8-floor `fig3` now *shows* the unit-quality scaling limit instead of hiding it behind
  a valid% bar.
- _(append new milestones here as the writing/figure phase progresses)_

### Figure/table readiness
- DONE + CONSISTENT + DOCUMENTED (see `experiments/results/FIGURES.md`): single-floor result figures
  (fig1-4) + random ref; 8-floor focused figures (fig1-3, no random); single-floor plans; paper-style
  8-floor multi-view renders; random-core plans (500k); all tables; settings footnotes on all;
  **CA rule diagram (Fig 1)**; **prior-work table (Table 1)**.
- TODO (architect): cell-type/static-rule + IoU diagram redraws (Fig 2-3) — optional polish, thesis
  versions exist. Then the WRITING (lit-review prose, reframe/abstract, disclosure, Results/Discussion).

---

## 1. TL;DR — current state
- The project is an RL system that designs modular-housing **massing** (a CA voxel grid; an agent
  places `corridor`/`builtup` cells around a fixed/random `core`; reward = built-up ratio + hall ratio
  + housing-unit compactness). It is a **2025 Bilkent MSc thesis**; a journal article derived from it
  got a **major revision**.
- We did **not** rewrite the method; we **strengthened the experiments + outputs** to answer the
  reviewer, and reframed the paper from "optimized system" → **methodological study**.
- **The empirical backbone is now DONE and consistent** (normalized observations, 5 seeds, single-floor
  + 8-floor). All result figures/tables/renders are regenerated and publication-quality.
- **Remaining work is writing/framing** (lit-review expansion, reframe/title, thesis disclosure, a CA
  neighbourhood diagram, English copyedit, prose) — see §9 and the WRITING_SKELETON.

## 2. The project (domain + code)
- Repo: this dir (`/Users/mansurmuazekici/Developer/AdaptiveModularity`); thesis cites
  `github.com/BetulKelesEkici/kaizen`. Authors: Betül Keleş Ekici, Houssame Eddine Hsain, Burcu
  Şenyapılı Özcan.
- Stack: **gymnasium 1.1.1 + stable_baselines3 2.6.0 (PPO) + sb3-contrib 2.6.0 (MaskablePPO) + optuna +
  matplotlib/opencv/numpy**, Python 3.12 in `.venv`.
- Original source files (domain): `env.py` (`BuildingMassingEnv`, mostly rendering), `building.py`
  (rules + reward math), `housing_unit_calculation.py` (IoU compactness), `cell.py`, `housing_unit.py`,
  `train_rl.py` (original training CLI), `hyperparameter_tuning.py` (Optuna). Heavy disposable data in
  `logs/` (original runs + TensorBoard).
- Source PDFs: `~/Downloads/tez.pdf` (150pp thesis), `~/Downloads/makale.pdf` (35pp article). Text dumps
  at `/tmp/tez.txt`, `/tmp/makale.txt` (harness Read can't run poppler; use pdftotext dumps).

## 3. The journey: original → reviewer → now
- **Original article framing:** "Adaptive Modularity: DRL for **Optimized** Modular Housing Massing" —
  presented Setting I (continuous Box action space + discounted PBRS → "no-action" failure) and
  Setting II (MultiDiscrete + constant invalid-penalty + γ=1 PBRS); single-floor validation + an 8-floor
  fixed-core penalty run framed as "scaling". Used **single training trajectories** (no seeds), penalty
  (not masking), unnormalized observations, TensorBoard-screenshot figures.
- **Reviewer verdict:** constructive **major revision**. Rated everything "Not really, but it could" /
  "Yes, but marginally" → skeleton is fine, needs strengthening not rebuilding. Explicitly values the
  methodological insights (PBRS failure, action-space adjustment, invalid-action issue, scaling).
- **Where we are now:** reframed as a **methodological study**; built a controlled, multi-seed,
  normalized experiment suite (masking ablation + baselines + core-diversity + 8-floor scaling); all
  evidence asks answered; only the writing/framing remains.

## 4. Reviewer recommendations — followed / softened / skipped (the key map)
**FOLLOWED (did the work):**
- Implement action masking **AND** penalty-vs-masking ablation (reviewer said "either…or"; we did both).
- Multiple seeds + variance (5 seeds, mean±std everywhere; cite Henderson et al. 2018, already in refs).
- Experimental-setup + hyperparameter table (`setup_table.md`).
- Random-agent baseline.
- Quantitative fixed-core vs randomized-core (diversity = pairwise Hamming + cell-type entropy; +perf).
- Publication-quality figures (variance bands, annotation, target bands, clear analytical titles).
- (New, beyond ask) 8-floor masking-vs-penalty **scaling** analysis.

**SOFTENED (reviewer's "prove it OR soften/remove the claim" escape hatch — we soften):**
- Reward-ratio architectural justification → present built-up 50–80%, hall 10–20%, ≤6-cell unit, 2×2
  core as **tunable design parameters**, NOT code/standard-derived (user decision: value-agnostic).
- "more adaptable / handles conflicting objectives" claim → keep but **soften**, supported by the
  ablation + random + core comparisons (we satisfy the reviewer's "one or more" list).
- Title/framing → narrowed to "framework / reward shaping / action-space design / scaling limits".

**SKIPPED / DECIDED NOT TO DO (with rationale):**
- **Greedy heuristic baseline** → user asked to REMOVE it entirely; random baseline + core diversity
  still satisfy the reviewer's "one or more" bar. (Code still has `make_greedy_policy` for tests, but it
  is excluded from all comparison figures/tables.)
- **Reward-term ablation (R1/R2/R4 on/off)** → OPTIONAL (it is only ONE of the reviewer's 7 "one or
  more" options, already satisfied). Not done; a cheap, high-value future add if a reviewer pushes.
- **CA-only / evolutionary / GAN head-to-head baselines** → not done (heavier; "one or more" satisfied).
- **Generalization across building sizes** → not done (MLP is fixed-size; flagged as future work / GNN).
- **Re-running Optuna tuning** → NOT redone; we reuse the thesis-tuned hyperparameters held FIXED across
  all conditions (fair for an ablation), and disclose it. Re-tuning is ~48h and unnecessary for validity.

## 5. What we built (new code, under `experiments/`) + base fixes
New package `experiments/`:
- `discrete_env.py` — `BuildingMassingDiscreteEnv(BuildingMassingEnv)`: flat `Discrete(F·R·C·2)` action
  space + `action_masks()` (built from the env's `is_available_for_*` flags) for MaskablePPO.
- `metrics.py` — geometry metrics (built-up%/hall%/compactness/#units/single-cell%/fill%), diversity
  (Hamming + entropy), episode rollout/eval helpers.
- `baselines.py` — `random_policy`, `make_greedy_policy` (greedy kept for tests, excluded from compares).
- `run_experiments.py` — condition×seed training, `MetricsCallback` (periodic eval → CSV), setup-table
  writer. Flags: `--floors --max_steps --outdir --conditions --core_mode --stable --skip`. **Retry on
  masked-softmax NaN** (perturbed init seed). `--stable` → conservative optimizer (lr 5e-5, clip 0.15).
- `run_parallel.py` — runs the matrix as independent OS processes (one per condition×seed, core_mode×seed)
  → `merge_results.py` → `make_figures.py`. `--floors/--max_steps/--conditions/--no_core/--stable/--prefix/--final`.
- `make_figures.py` (`--resultsdir`), `make_tables.py` (`--resultsdir`), `merge_results.py`.
- `tests/test_discrete_env.py` — 6 tests (decode bijection, action-mask validity, masking→0 invalid,
  reset-seed reproducibility, fixed-core unchanged, **multi-env no-corruption regression**). All pass.

Base-code edits (small, in original files):
- `building.py` — `+random_core` param (re-enables randomized core); removed a per-step debug print;
  **housing-unit ids made per-Building** (`self._next_unit_id`) — see bug #2 below.
- `env.py` — `reset(seed)` now seeds (was ignored); configurable `INVALID_ACTION_MODE` /`INVALID_PENALTY`
  /`RANDOM_CORE`; `_resolve_action` helper (shared reward logic); **observation normalization** (all 4
  features → [0,1]); fixed obs-space bound (`feature_highs` all 1.0).
- `requirements.txt` — `+sb3_contrib==2.6.0`. `pytest` installed in venv.

**Two real bugs found & fixed during this work (important context):**
1. **Obs-space bound bug** (pre-existing): cell-type high was declared 1 but ranges 0–3 → check_env
   failed. Fixed (now normalized to [0,1]).
2. **Shared class-counter corruption** (in MY first harness, NOT the original): `Cell`/`Housing_unit`
   used class-level id counters; with multiple envs in one process (DummyVecEnv n_envs=4) the
   `Housing_unit` counter got stomped across envs → corrupted `housing_units` (398 invariant violations
   vs 0 for one env). Fixed: per-Building ids. The ORIGINAL thesis code used SubprocVecEnv → never hit
   this; its results are valid.
3. **MaskablePPO numerical fragility** (a finding, not a bug): masked softmax produces NaNs on the very
   sparse action space — intermittent at single-floor (1/5 seeds), systematic at 8-floor. Mitigated by
   (a) observation normalization, (b) retry-with-perturbed-seed, (c) `--stable` conservative optimizer at
   8-floor. Worth a methodological sentence (on-theme with "scaling limits").

## 6. Final experimental results (normalized obs, 5 seeds, mean±std)
**Single-floor 1×10×10, MAX_STEPS 400, tuned HP** (`experiments/results/`):
| Condition | valid% | built-up% (tgt 50–80) | hall% (10–20) | compactness | single-cell% |
|---|---|---|---|---|---|
| MultiDiscrete+penalty (Setting II) | 14.6±1.1 | 46.5 | 10.4 | 0.712 | 9.3 |
| Discrete+penalty | 16.0±0.8 | 49.4 | 12.4 | 0.711 | 11.8 |
| Discrete+no-penalty | 14.9±1.2 | 44.8 | 12.1 | 0.729 | 8.5 |
| **Discrete+MASKING** | **98.9±0.04** | **72.9** | **17.0** | **0.842** | **1.0** |
| Random (no training) | 11.1 | 31.6 | 12.8 | 0.736 | 14.8 |

Core (masking model, eval under fixed core): **fixed** Hamming 0.021±0.015, built-up 71.4%; **random**
Hamming 0.107±0.034, built-up 65.4% → randomized core ≈5× more diverse at a small built-up cost.

**8-floor 8×10×10, MAX_STEPS 1200, `--stable` HP, 5 seeds** (`experiments/results_8floor/`):
| Condition | valid% | built-up% | hall% | compactness | fill% |
|---|---|---|---|---|---|
| MultiDiscrete+penalty | 27.4 | 30.7 | 10.5 | 0.747 | 42.9 |
| Discrete+penalty | 26.4 | 27.6 | 12.0 | 0.758 | 41.3 |
| **Discrete+MASKING** | **99.8** | **50.1** | 14.7 | **0.680** | **67.5** |
| Random | 11.2 | 10.7 | 6.2 | 0.793 | 17.6 |

**Headline findings:** (1) masking near-eliminates invalid actions (≈99% vs ≈15%) and is the only config
in the target built-up band; (2) constant penalty ≈ no-penalty ≈ barely-above-random → the paper's
penalty mechanism is nearly inert; (3) built-up coverage is downstream of valid-action efficiency under a
fixed step budget; (4) at 8-floor masking still dominates validity+coverage but **compactness drops
(0.68 vs 0.84)** → at scale the residual challenge is unit-level spatial quality, not validity; (5)
randomized core ≈5× more diverse.

## 7. Output artifacts — what's usable, what stays, what changes
**USABLE / READY (regenerate with the scripts; all normalized + 5-seed):**
- Figures single-floor: `experiments/results/figures/fig1_valid_actions.png` (valid% curve + random ref),
  `fig2_builtup_progress.png`, `fig3_final_metrics.png` (bars + target bands), `fig4_core_diversity.png`.
- Figures 8-floor: `experiments/results_8floor/figures/fig1..3`.
- Tables: `experiments/results/setup_table.md`, `experiments/results/tables.md` (single-floor Table
  2/3), `experiments/results_8floor/tables.md` (8-floor).
- Renders: `experiments/results/samples/` — `sf_masking_1/2_plan.png`, `sf_penalty_plan.png` (single-floor
  plans), `mf_masking_isometric.png`, `mf_penalty_isometric.png` (8-floor), `randomcore_sample1..3_plan.png`.
- Raw CSVs: `learning_curves.csv`, `baselines.csv`, `core_diversity.csv` (+ 8-floor equivalents).

**STAYS from the original paper/thesis (reuse, maybe redraw):** Intro context; CA fundamentals
(Moore/von Neumann, Wolfram, Frazer); the PBRS failure narrative (Setting I); MDP formulation basics; the
IoU/compactness concept; cell-type + static-rule diagrams (redraw cleanly); the Optuna tuning
methodology/results (Table A.1 hyperparameters).

**CHANGES / REPLACED:** title + framing + contributions; literature review (expand 3 ways + prior-work
table); add a Method "Action-space design" subsection (Box→MultiDiscrete→flat-Discrete+masking); **ALL
results figures** (old TensorBoard screenshots → new multi-seed normalized figures); all results numbers;
new ablation/baseline/core/scaling results; discussion (why penalty fails, scaling limits, compactness);
new disclosure + stronger conclusions.

## 8. Key decisions + rationale (so a new agent doesn't relitigate)
- **Reframe to methodological study** (user-approved). The thesis itself calls the work a "baseline
  exploration," so this is consistent, not a contradiction.
- **Reward ratios as parameters** (not code-justified) — uses the reviewer's "soften" path.
- **Single-floor = controlled ablation testbed; 8-floor = scaling validation.** Standard, rigorous; not a
  weakness. Full 4-condition ablation only at single-floor; 8-floor confirms the headline at scale.
- **Two HP setups, disclosed:** single-floor tuned HP; 8-floor conservative `--stable` (lr 5e-5, clip
  0.15) for MaskablePPO stability, applied uniformly to all 8-floor conditions.
- **Masking is the ablation's best endpoint, not "the one experiment."** Keep penalty/Setting II as the
  baseline that gives the comparison meaning; downstream studies (renders, diversity, scaling) use the
  masking model.
- **Re-ran everything after obs normalization** for consistency — the story held; numbers shifted slightly.

## 9. My assessment (where the paper is heading) + what's missing
**Assessment:** The paper is evolving from an over-claimed "optimization system" into a **rigorous,
honest methodological study** — exactly the direction the reviewer signaled would make it publishable.
The empirical case is now strong and internally consistent: a controlled multi-seed ablation with a
clean, large, mechanistically-explained effect (masking), proper baselines, quantified diversity, and an
honest scaling analysis that even surfaces a new limit (compactness at scale). This directly converts the
reviewer's "Not really, but it could" into "could" achieved. **The hard part (experiments/evidence) is
done; acceptance now hinges on writing/framing.**

**What's still missing (all writing/figure, none blocking empirically):**
1. **Literature review expansion** (3 directions) + **prior-work comparison table** — the single biggest
   remaining lift; needs domain reading (architect + RL).
2. **Reframe/title + contribution paragraph + abstract rewrite.**
3. **Thesis→article disclosure statement** (reviewer explicitly asked).
4. **CA neighbourhood-rule diagram** (Fig 1, reviewer-requested) + redraw cell-type/IoU diagrams.
5. **Stronger conclusions** + **English copyedit**.
6. (Optional, cheap, high-value if a reviewer pushes) **reward-term ablation R1/R2/R4 on-off**.
7. Decide TensorBoard-style RL-diagnostic curves (value_loss/entropy): our CSV curves are better
   (multi-seed); the original 8-floor TB logs in `logs/` can be re-rendered if wanted (needs `tensorboard`/
   `tbparse` install).

## 10. How to run / reproduce
- Env: Python 3.12 venv at `.venv`. Always prefix `MPLBACKEND=Agg PYTHONPATH=.`.
- Tests: `MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python -m pytest experiments/tests/ -q`.
- Single-floor full matrix (≈20 min): `… experiments/run_parallel.py --timesteps 500000 --seeds 0 1 2 3 4 --max_workers 10`.
- 8-floor scaling (≈20 min): `… experiments/run_parallel.py --floors 8 --max_steps 1200 --timesteps 600000 --seeds 0 1 2 3 4 --conditions md_penalty disc_penalty disc_mask --no_core --stable --prefix experiments/results_8floor_par --final experiments/results_8floor`.
- Figures/tables: `… experiments/make_figures.py --resultsdir <dir>` ; `… experiments/make_tables.py --resultsdir <dir>`.
- Renders: ad-hoc scripts loaded models from `experiments/results*_par/abl_*/models/*.zip` (MaskablePPO for
  disc_mask, PPO for others); render via `env.render('rgb_array', save_path=...)` and
  `env._generate_single_floor_view(floor)`.

## 11. Pointers
- **`experiments/results/WRITING_SKELETON.md`** — paragraph-level writing plan + figure/table placement +
  reviewer-comment→location map + division of labour. **Start writing from there.**
- Project memory (this session): `…/.claude/projects/-Users-mansurmuazekici-Developer-AdaptiveModularity/memory/`
  (project-overview, code-map, experiment-findings, paper-and-review, revision-plan, paper-narrative, env-setup, known-issues).
- Reviewer report: in the original chat; key asks summarized in §4 above and in `paper-and-review` memory.

## 12. Suggested next session opening move
1. Read this file + `WRITING_SKELETON.md`. 2. Confirm the result artifacts in §7 exist (re-run scripts in
§10 if needed). 3. Start the writing phase per §9: lit-review + reframe/abstract + disclosure + CA diagram,
then Results/Discussion prose (data is ready). 4. Keep the reward-ratio "parameters" framing and the
two-HP-setup disclosure.
