# FIGURES.md — figure/render documentation (rebuilt after the critical quality pass)

Every result figure/render below: how it is generated, what it shows, a ready caption, and the honest
message. Numbers are the FINAL normalized 5-seed results, and every render was regenerated from the
models that actually reproduce those CSVs (see the model-loading note).

## Read first — scope, generation, and one important gotcha
- **Single-floor** = the controlled **full 4-condition ablation** + a **random** reference. Env 1×10×10,
  MAX_STEPS=400, **500k** timesteps, **5 seeds**, **tuned** PPO HP.
- **8-floor** = a **focused scaling confirmation** of the winner (masking) vs. the penalty baselines —
  **3 conditions, no random, no `disc_none`** (intentional: it validates the headline at scale, not the
  full ablation). Env 8×10×10, MAX_STEPS=1200, **600k** timesteps, **5 seeds**, **conservative optimizer
  (lr 5e-5, clip 0.15)** for MaskablePPO stability.
- **Condition colours are identical everywhere:** MultiDiscrete+penalty (gray), Discrete+penalty (blue),
  Discrete+no-penalty (red), Discrete+masking (green), Random (purple, dashed).
- **Render palette = the project's original scheme:** core gray, hall light gray, empty white, housing
  units the env's 16-colour blue/purple/cyan palette (`BuildingMassingEnv.UNIT_COLORS`, cycled by unit).
  Each render annotates **step count · built-up % · hall/fill % · compactness** (compactness is a reward
  term, so it is shown).
- **Renders are representative, not cherry-picked:** the *median* built-up rollout over several seeds.
- ⚠️ **Model-loading gotcha:** renders MUST load the final models from the `*_par/` dirs
  (`experiments/results_par/abl_*/models/`, `experiments/results_8floor_par/abl_*/models/`). The
  `experiments/results/models/` directory holds **stale pre-final-run checkpoints** (e.g. its
  `disc_mask_seed0` builds ~61%, not the logged 74%). `experiments/render_clean.py` already points at the
  correct dirs.

## Generators
- Result charts: `experiments/make_figures.py --resultsdir <dir> [--no_baseline] [--env_note ...]`.
- Building renders: `MPLBACKEND=Agg PYTHONPATH=. .venv/bin/python -m experiments.render_clean`
  (replaces the old debug-titled `env.render`; subcommand `--only {single,multi,core}`).
- CA diagram: `experiments/make_ca_diagram.py`. Tables: `experiments/make_tables.py`.

---

## SINGLE-FLOOR (full ablation)

### Fig 4 — Valid-action rate over training
- File: `experiments/results/figures/fig1_valid_actions.png`. 4 ablation + random (dashed).
- **Caption:** "Valid-action rate over training (single-floor, 5 seeds, mean ± std). Masking holds ≈99%
  valid actions *by construction* from the first step; the penalty / no-penalty / MultiDiscrete-penalty
  variants stay near ≈15% throughout — barely above the untrained random agent (≈11%) — i.e. a constant
  penalty never teaches the policy to avoid invalid placements."
- Message: masking removes invalidity structurally; penalties do not *learn* it.

### Fig 5 — Final-state architecture metrics (2×2)
- File: `experiments/results/figures/fig3_final_metrics.png`. Panels: built-up % (target 50–80 band),
  hall % (10–20 band), compactness (IoU), **isolated single-cell units %** (lower = better). 4 ablation +
  random. (Valid % is deliberately NOT a panel here — it is Fig 4, and for masking it is ≈99% by
  construction, so a bar would be near-tautological.)
- **Caption:** "Final-state metrics (single-floor, 5 seeds, mean ± std). Masking is the only configuration
  whose built-up (72.9%) and hall (17.0%) ratios fall in the target bands, with the highest compactness
  (0.842) and essentially no isolated single-cell units; penalties cluster well below the built-up band."
- **Compactness caveat (for the prose):** compactness is largely set by the env's greedy unit-merging
  rule, so it is best read as a *consequence* of masking producing a denser, more mergeable layout rather
  than as a directly optimised objective — and the advantage does **not** persist at scale (see Fig 9).

### Fig 6 — Single-floor plans, masking vs penalty
- Files: `samples/sf_masking_1_plan.png`, `sf_masking_2_plan.png`, `sf_penalty_plan.png`.
- **Caption:** "Representative single-floor plans (title = step · built-up · hall · compactness). Masking
  (~75% built-up, compactness ≈0.86) produces a dense, ordered set of compact units around the core with
  hall circulation; the Setting-II penalty model (~45%) leaves the floor partially built with gaps."

### (optional) Fig — Built-up ratio over training
- `experiments/results/figures/fig2_builtup_progress.png` (4 conditions + random ref).

### Fig 7 — Fixed vs randomized core: diversity
- File: `experiments/results/figures/fig4_core_diversity.png`. Masking model, 5 seeds, 20 layouts/seed
  under a fixed core.
- **Caption:** "Output diversity and built-up ratio for masking models trained with a fixed vs. randomized
  core. Randomized-core training is ≈5× more diverse (mean pairwise Hamming 0.107 vs 0.021; cell-type
  entropy 0.302 vs 0.063) at a small built-up cost (65.4% vs 71.4%)."

### Fig 8 — Randomized-core plans (×3)
- Files: `samples/randomcore_sample1..3_plan.png` (model `models_render/randomcore_masking_500k.zip`,
  three different random cores).
- **Caption:** "Three masking outputs under different randomized core positions (built-up 66/65/62%): the
  building reorganizes around each core — the visual counterpart of the diversity in Fig 7."

---

## 8-FLOOR (focused scaling confirmation)

### Fig 9 — 8-floor metrics, masking vs penalty (2×2)
- File: `experiments/results_8floor/figures/fig3_final_metrics.png` (3 conditions, no random).
  Companion curve: `figures/fig1_valid_actions.png`.
- **Caption:** "Final-state metrics at 8 floors (5 seeds, mean ± std). Masking reaches the built-up band
  (50.1%) and the hall band, and (Fig-1 curve) sustains ≈99.8% valid actions. But at scale its
  compactness drops to **0.680 — below both penalty baselines (≈0.75–0.76)** — and it shows no advantage
  in isolated single-cell units, exposing unit-level spatial quality as the residual scaling challenge."
- Message: masking still wins validity + coverage at scale, but unit quality does **not** scale with it —
  an honest limit, not hidden by a valid-action bar.

### Fig 10 — 8-floor building, paper-style multi-view
- Masking: `samples/mf_masking_floors/{floors_collage.png, isometric.png}`. Penalty:
  `samples/mf_penalty_floors/{…}`. (Exploded-isometric views removed — uninformative.)
- **Caption:** "Eight-floor massing by the masking model — floor-by-floor plans and isometric (title =
  steps · built-up · fill · compactness; ~51% built-up, compactness ≈0.70). Each floor centers on the
  vertical core with hall circulation and compact units; cf. the sparser Setting-II penalty model."

---

## Methodology figures
- **Fig 1** — CA neighbourhood + availability-rule diagram. DONE: `figures/fig_ca_rules.png`
  (`experiments/make_ca_diagram.py`).
- **Fig 2** — cell types + static rule layer (redraw thesis Fig 4.3–4.4). TODO (architect).
- **Fig 3** — IoU/compactness definition (redraw thesis Fig 4.6). TODO (architect).

## Tables
- **Table 1 — prior-work comparison:** `experiments/results/prior_work_table.md`.
- `experiments/results/setup_table.md` (Table 2). `experiments/results/tables.md` (Tables 3–4).
- `experiments/results_8floor/tables.md` (Table 5).
