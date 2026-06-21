# Results Tables

## Table 2. Final-state performance by condition (single-floor, mean ± std over 5 seeds)

| Condition | Valid action % | Built-up % (target 50–80) | Hall % (target 10–20) | Compactness (IoU) | Single-cell units % |
|---|---|---|---|---|---|
| MultiDiscrete + penalty (Setting II) | 14.6 ± 1.1 | 46.5 ± 3.0 | 10.4 ± 0.9 | 0.712 ± 0.032 | 9.3 ± 2.2 |
| Discrete + penalty | 16.0 ± 0.8 | 49.4 ± 4.1 | 12.4 ± 0.4 | 0.711 ± 0.020 | 11.8 ± 5.8 |
| Discrete + no penalty | 14.9 ± 1.2 | 44.8 ± 1.8 | 12.1 ± 0.6 | 0.729 ± 0.022 | 8.5 ± 3.2 |
| Discrete + masking | 98.9 ± 0.0 | 72.9 ± 1.7 | 17.0 ± 2.0 | 0.836 ± 0.083 | 0.8 ± 1.2 |
| Random agent (no training) | 11.1 | 31.6 | 12.8 | 0.736 | 14.8 |

## Table 3. Fixed vs. randomized core (masking model, mean ± std over 5 seeds; evaluated under a fixed core)

| Core mode | Diversity — pairwise Hamming | Diversity — cell-type entropy | Built-up % | Compactness (IoU) |
|---|---|---|---|---|
| Fixed core | 0.021 ± 0.015 | 0.035 ± 0.023 | 71.4 | 0.814 |
| Random core | 0.107 ± 0.034 | 0.164 ± 0.052 | 65.4 | 0.756 |
