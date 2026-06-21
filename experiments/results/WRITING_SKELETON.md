# Revision Writing Skeleton — "Adaptive Modularity" → methodological reframe

Paragraph-level plan: what each section says, which figure/table goes where, and which reviewer
comment it answers. Numbers below are the FINAL normalized 5-seed results (single-floor = tuned HP;
8-floor = `--stable` config). **Do not edit the live manuscript from this — this is the map.**

Legend for reviewer mapping: [R-RQ]=research question/contribution, [R-LIT]=literature,
[R-SETUP]=setup table, [R-SEED]=multi-seed/variance, [R-MASK]=invalid-action/masking,
[R-JUST]=reward justification, [R-CLAIM]="more adaptable" claim, [R-DISC]=thesis disclosure,
[R-FIG]=figures, [R-TITLE]=title, [R-CONC]=conclusions.

---

## 0. Title & overall framing  [R-TITLE][R-RQ]
- **New title (adopt):** *"A CA-Constrained Reinforcement Learning Environment for Modular Housing
  Massing: Reward Shaping, Action-Space Design, and Scaling Limits."*
- **One-line reframe:** drop "optimized … system"; position the work as a **methodological study** of
  how environment-design choices (reward shaping, action-space encoding, invalid-action handling)
  govern whether an RL agent can learn architectural massing — culminating in action masking, and
  characterizing what still limits the approach at scale.

## 1. Abstract (rewrite) — ~200 words
Sentence plan: (1) problem = modular housing massing as sequential decision-making; (2) we build a
CA-constrained RL environment and study the **design choices** that make it learnable; (3) we document
a PBRS failure (γ) and its γ=1 fix; (4) we run a controlled **action-space / invalid-action ablation**
(MultiDiscrete+penalty → flat-Discrete+penalty → +masking) over 5 seeds; (5) **finding:** masking
near-eliminates invalid actions (≈99% valid vs ≈15% for penalties) and is the only configuration that
reaches target built-up/hall ratios; (6) it scales to 8 floors but exposes residual limits (numerical
fragility of masked PG; degraded unit compactness at scale); (7) we also quantify fixed- vs
randomized-core diversity. Frame as baseline/methodology, not a finished optimizer.

---

## 2. Section 1 — Introduction  [R-RQ]
- **P1** Context: modular construction promise + limited spatial diversity (keep existing).
- **P2** Generative design / why feedback-driven (keep, trim).
- **P3 (NEW, key):** explicit **research question** — *"What environment-design choices (state/action
  encoding, invalid-action handling, reward shaping) determine whether a DRL agent can learn valid,
  spec-compliant modular massing, and how do these choices behave as the problem scales?"*
- **P4 (NEW):** **prioritized contributions** (the reviewer wants novelty ranked):
  1. A **CA-constrained RL environment** that encodes architectural feasibility as hard constraints
     (action availability) + soft objectives (reward).
  2. An **action-space design study** (Box→MultiDiscrete→flat-Discrete+masking) with measured trade-offs.
  3. A **reward-shaping case study**: the discounted-PBRS "no-action" failure and the γ=1 fix.
  4. **Scaling analysis**: masking's gains hold at 8 floors but reveal numerical-stability and
     unit-compactness limits.
  5. Quantified **fixed- vs randomized-core diversity**.
- **P5:** scope/limits sentence ("baseline exploration, not a finished system").

## 3. Section 2 — Background / Related Work  [R-LIT]  ← biggest writing lift
Three required directions (reviewer): 
- **2.1 RL in architectural design** — synthesize, don't list: Wang & Snooks (voxel form, DQN/PPO),
  Akizuki et al. (modular block generation), Kakooee & Dillenburger (layout via laser-walls, PPO),
  Zhu et al. (assembly planning), **Hosmer et al. (WFC + RL — the closest precedent)**. For each: what
  policy-learning problem they faced (reward design, action selection, constraint handling) and **how
  this paper extends them** (explicit CA hard-constraint layer + action-space/invalid-action study).
- **2.2 RL vs other computational design** — short comparison of CA (Araghi & Stouffs), shape grammars,
  evolutionary/MOO (Sharafi UMM), graph/GAN (Ghannad & Lee CoGAN, Liu GC-GAN), WFC (Zhao). One
  sentence each + **why RL differs** (feedback-driven, no dataset, adapts to objectives). → **Table 1
  (NEW): prior-work comparison** (method | learning? | multi-objective? | constraints | limitation).
- **2.3 Explicit research gap** (1 short paragraph): prior work rarely isolates *how* action-space and
  invalid-action design affect learnability in a hard-constrained architectural environment — our gap.
- **CA fundamentals** stay (Moore/von Neumann, Wolfram, Frazer).

## 4. Section 3 — Method  [R-SETUP][R-MASK][R-JUST]
- **3.1 CA environment** — grid, 4 cell types, fixed 2×2 core, availability rules. 
  - **Fig 1 (NEW, reviewer-requested):** clean **CA neighbourhood-rule diagram** (von Neumann + the
    availability/expansion rule). [R-FIG]
  - **Fig 2:** cell types + static rule layer (reuse thesis Fig 4.3–4.4, redrawn).
  - **3.1.x Soft objectives as PARAMETERS** [R-JUST]: state built-up 50–80%, hall 10–20%, ≤6-cell
    units, 2×2 core as **tunable design parameters that bound the search**, NOT claimed-optimal or
    code-derived. One honest sentence: "these targets are illustrative parameters; the contribution is
    the mechanism, not the specific values." → this *softens* per the reviewer's prove-or-soften.
  - **Fig 3:** IoU/compactness ("cuboid rate") definition (reuse thesis Fig 4.6).
- **3.2 MDP formulation** — state (normalized [0,1] features: cell-type, two availability flags,
  unit-id; +step), action, transition, reward (R1 built-up, R2 hall, R4 compactness; note R3 removed).
  PBRS with γ=1 (the fix). Mention observation normalization explicitly. 
- **3.3 Action-space design (NEW core methods subsection)** [R-MASK]: the progression —
  Box (rounding artefacts) → MultiDiscrete (stable gradients, but per-axis factorization **cannot mask
  per-cell validity**) → **flat Discrete (one index per cell×type) + MaskablePPO** (exact masking).
  Define the three invalid-action handlings compared: none / constant penalty / masking.
- **3.4 Experimental design** [R-SEED]: ablation matrix (4 conditions × 5 seeds, single-floor) +
  baselines (random) + fixed/random-core + 8-floor scaling. Metrics: valid-action %, built-up %, hall
  %, compactness (IoU), single-cell-unit %, diversity (pairwise Hamming, cell-type entropy). 5 seeds,
  mean±std (cite Henderson et al. 2018 — already in refs).
  - **Table 2 (NEW): experimental setup + hyperparameters** (`setup_table.md`). Note: single-floor uses
    tuned HP; **8-floor uses a conservative optimizer (lr 5e-5, clip 0.15) for MaskablePPO stability,
    applied uniformly** — disclose in the table caption.

## 5. Section 4 — Results  (split per reviewer "ayrı ayrı")
- **4.1 PBRS failure (keep)** — discounted-PBRS "no-action" pathology + γ=1 fix. (thesis Fig 4.10–4.11)
- **4.2 Action-space / invalid-action ablation (NEW, headline)** [R-MASK][R-SEED][R-CLAIM]
  - **Fig 4:** valid-action % vs training, 4 conditions + random ref band. Message: *masking ≈99% from
    the start; penalties stay ≈15% (≈ random 11%) across all of training.* (`figures/fig1`)
  - **Fig 5:** final-state metrics bars (built-up/hall/compactness/valid) with target bands + random.
    (`figures/fig3`)  → **Table 3:** Table 2 from `tables.md`.
  - Text: penalty ≈ no-penalty (constant penalty adds ~nothing); masking is the only config in the
    50–80% built-up band; single-cell units → 0% under masking.
- **4.3 Architectural quality of outputs (NEW)** 
  - **Fig 6:** single-floor floor-plans, masking (≈75% built-up, ordered units) vs penalty (≈53%,
    gappy). (`samples/sf_masking_1_plan`, `sf_penalty_plan`)
  - Connect to the causal chain: under a fixed step budget, built-up coverage is downstream of
    valid-action efficiency → masking fills; penalties cannot.
- **4.4 Diversity: fixed vs randomized core (NEW)** [R-CLAIM]
  - **Fig 7:** diversity bars (Hamming/entropy/built-up), fixed vs random. (`figures/fig4`)
    → **Table 4:** Table 3 from `tables.md`.
  - **Fig 8:** three randomized-core floor-plans (visibly different). (`samples/randomcore_*`)
  - Text: randomized core ≈5× more diverse (Hamming 0.11 vs 0.02) at a small built-up cost — quantifies
    the prior qualitative claim.
- **4.5 Scaling to 8 floors (NEW)** [R-TITLE]
  - **Fig 9:** 8-floor isometrics, masking (filled) vs penalty (sparse). (`samples/mf_*_isometric`)
  - **Fig 10:** 8-floor metric bars. (`results_8floor/figures/fig3`) → **Table 5** (`results_8floor/tables.md`)
  - Text: masking scales on validity/coverage (99.8% valid, 50% built-up in-band) BUT (a) MaskablePPO
    is numerically fragile at 1600-action scale → conservative optimizer needed; (b) **compactness
    drops (0.68 vs 0.84)** → at scale, validity is solved and the residual challenge is unit-level
    spatial quality.

## 6. Section 5 — Discussion  [R-CONC][R-CLAIM]
- Why penalty fails (mechanism): sparse joint validity + small/late signal; masking redirects gradient
  to valid actions only (Huang & Ontañón 2022, already cited). 
- MultiDiscrete trade-off: stabilized gradients but blocks per-cell masking → flat Discrete needed.
- Completeness ↔ diversity trade-off (fixed vs random core).
- Compactness is largely env/rule-driven, not learned — and degrades at scale (honest limit).
- **Soften the "more adaptable / handles conflicting objectives" claim** [R-CLAIM]: state it as
  *supported by* the ablation + random/core comparisons, not as a proven optimization superiority.
- Limitations: MLP (fixed building size), no inter-floor structure, masked-PG numerical fragility,
  parameters not grounded in codes.

## 7. Section 6 — Conclusion  [R-CONC]
Restate as methodology: identifies which design choices govern learnability; masking is the principled
fix; names the open challenges (stability, compactness, generalization). Future work: GNN/attention
policy for size-generalization, action masking at scale stabilization, environmental-performance
rewards, inter-floor connectivity.

## 8. Disclosure (NEW, required)  [R-DISC]
Short statement: derived from the 2025 Bilkent MSc thesis; **what is new in the article** — multi-seed
ablation, action masking + MaskablePPO, observation normalization, random-agent baseline, quantified
core-diversity, 8-floor masking/scaling analysis, publication-quality multi-seed figures.

## 9. One sentence to add (hyperparameters)  [R-SETUP]
"Hyperparameters were tuned (Optuna) on the baseline configuration and held fixed across all conditions
to keep the comparison controlled; the 8-floor experiments used a more conservative optimizer for
MaskablePPO numerical stability, applied uniformly."

---

## Figure / Table inventory (final files)
| # | Content | Source file | Status |
|---|---|---|---|
| Fig 1 | CA neighbourhood-rule diagram | **to draw** (architect) | TODO |
| Fig 2 | cell types + static rule layer | thesis Fig 4.3–4.4 (redraw) | reuse |
| Fig 3 | IoU compactness | thesis Fig 4.6 (redraw) | reuse |
| Fig 4 | valid-action% curve + random ref | `figures/fig1_valid_actions.png` | ✅ |
| Fig 5 | final metrics bars | `figures/fig3_final_metrics.png` | ✅ |
| Fig 6 | single-floor plans masking vs penalty | `samples/sf_masking_1_plan.png`, `sf_penalty_plan.png` | ✅ |
| Fig 7 | core diversity bars | `figures/fig4_core_diversity.png` | ✅ |
| Fig 8 | randomized-core plans (×3) | `samples/randomcore_*_plan.png` | ✅ |
| Fig 9 | 8-floor isometrics masking vs penalty | `samples/mf_masking_isometric.png`, `mf_penalty_isometric.png` | ✅ |
| Fig 10 | 8-floor metric bars | `results_8floor/figures/fig3_final_metrics.png` | ✅ |
| (opt) | built-up% learning curve | `figures/fig2_builtup_progress.png` | ✅ |
| Table 1 | prior-work comparison | **to write** | TODO |
| Table 2 | experimental setup + hyperparameters | `setup_table.md` | ✅ |
| Table 3 | single-floor final metrics | `tables.md` (Table 2) | ✅ |
| Table 4 | fixed vs random core | `tables.md` (Table 3) | ✅ |
| Table 5 | 8-floor final metrics | `results_8floor/tables.md` | ✅ |

## Reviewer comment → where addressed
| Reviewer ask | Addressed in |
|---|---|
| Narrow claim / methodological reframe / title | §0, §1, abstract |
| Lit review (3 directions) + prioritize novelty | §3 (2.1–2.3) + Table 1 + §2 P4 |
| Experimental setup table | §4 Table 2 |
| Multiple seeds + variance | §4.4 (all figs/tables mean±std, 5 seeds) |
| Invalid-action: masking OR ablation | §4.2 + §3.3 (BOTH done) |
| Reward justification (or soften) | §3.1.x (softened → parameters) |
| "More adaptable" claim (one-or-more / soften) | §4.2 (random) + §4.4 (core) + §6 (softened) |
| Thesis disclosure | §8 |
| Better figures (scale, annotation, variance) | all Fig 4–10 (publication-quality) |
| Conclusions stronger | §6, §7 |
| CA neighbourhood diagram | Fig 1 (to draw) |
| English copyedit | final pass |

## Division of labour
- **Architect (wife):** Fig 1 (CA diagram), Fig 2/3 redraws, Table 1, §2 lit-review prose, §3.1
  architectural framing, copyedit. 
- **Data-driven (done/ready):** all result figures/tables/numbers, §4 results text scaffolding, §5
  mechanism explanations, §8 disclosure, §9 hyperparameter sentence.
