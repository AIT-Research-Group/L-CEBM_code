# Verification against the paper (v20)

All tables and quoted numbers reproduced: **YES**

Tables 3-5 rebuilt from `per_scenario_test.csv` (mean over the nine test scenarios for each seed, then mean ± population standard deviation over seeds 42, 43, 44):

| Table | Row | Recomputed from per-scenario files | Printed in v20 | Match |
|---|---|---|---|---|
| Table 3 | Reference ensemble (floor) | `– 4.10 7.02 0.00 0.00 0.50 0.78 0.94 329 562` | `– 4.10 7.02 0.00 0.00 0.50 0.78 0.94 329 562` | yes |
| Table 3 | B1 Constant velocity | `0.64 4.97 8.84 1.23 3.16 0.58 0.84 0.95 440 820` | `0.64 4.97 8.84 1.23 3.16 0.58 0.84 0.95 440 820` | yes |
| Table 3 | B2 Leeway baseline | `0.46 4.58 7.85 0.46 1.23 0.57 0.84 0.95 387 786` | `0.46 4.58 7.85 0.46 1.23 0.57 0.84 0.95 387 786` | yes |
| Table 3 | B3 Deterministic Transformer | `0.36±<0.01 4.52±<0.01 7.73±<0.01 0.36±<0.01 0.84±0.03 0.57±<0.01 0.84±<0.01 0.95±<0.01 385±1 772±1` | `0.36±<0.01 4.52±<0.01 7.73±<0.01 0.36±<0.01 0.84±0.03 0.57±<0.01 0.84±<0.01 0.95±<0.01 385±1 772±1` | yes |
| Table 3 | Gaussian latent | `0.20±0.05 3.90±0.13 7.14±0.30 0.29±0.07 0.96±0.26 0.52±0.05 0.86±0.03 0.95±0.01 386±34 710±46` | `0.20±0.05 3.90±0.13 7.14±0.30 0.29±0.07 0.96±0.26 0.52±0.05 0.86±0.03 0.95±0.01 386±34 710±46` | yes |
| Table 3 | L-CEBM stage 1 | `0.30±0.03 3.47±0.11 6.35±0.21 0.32±0.05 0.93±0.32 0.45±0.01 0.72±0.02 0.89±0.01 245±9 437±21` | `0.30±0.03 3.47±0.11 6.35±0.21 0.32±0.05 0.93±0.32 0.45±0.01 0.72±0.02 0.89±0.01 245±9 437±21` | yes |
| Table 3 | L-CEBM stage 2 | `0.36±0.06 3.76±0.06 7.09±0.16 0.24±0.01 0.64±0.11 0.54±0.01 0.82±0.02 0.93±0.01 319±18 587±50` | `0.36±0.06 3.76±0.06 7.09±0.16 0.24±0.01 0.64±0.11 0.54±0.01 0.82±0.02 0.93±0.01 319±18 587±50` | yes |
| Table 4 | B1 Constant velocity | `3.26 0.90 0.98 572 1142 1.14 1.18` | `3.26 0.90 0.98 572 1142 1.14 1.18` | yes |
| Table 4 | B2 Leeway baseline | `1.45 0.90 0.97 503 1039 1.14 1.15` | `1.45 0.90 0.97 503 1039 1.14 1.15` | yes |
| Table 4 | B3 Deterministic Transformer | `0.85±0.03 0.90±0.01 0.98±0.01 533±3 997±10 1.18±<0.01 1.14±<0.01` | `0.85±0.03 0.90±0.01 0.98±0.01 533±3 997±10 1.18±<0.01 1.14±<0.01` | yes |
| Table 4 | Gaussian latent | `0.75±0.07 0.88±0.01 0.97±<0.01 400±13 780±20 1.02±0.05 1.05±0.02` | `0.75±0.07 0.88±0.01 0.97±<0.01 400±13 780±20 1.02±0.05 1.05±0.02` | yes |
| Table 4 | L-CEBM stage 1 | `0.78±0.24 0.86±<0.01 0.96±<0.01 374±2 810±17 1.24±0.02 1.36±0.03` | `0.78±0.24 0.86±<0.01 0.96±<0.01 374±2 810±17 1.24±0.02 1.36±0.03` | yes |
| Table 4 | L-CEBM stage 2 | `0.71±0.12 0.86±0.01 0.97±0.01 378±10 772±17 1.09±0.04 1.15±0.05` | `0.71±0.12 0.86±0.01 0.97±0.01 378±10 772±17 1.09±0.04 1.15±0.05` | yes |
| Table 5 | L-CEBM | `0.64±0.11 0.24±0.01 0.82±0.02 0.93±0.01 319±18 587±50` | `0.64±0.11 0.24±0.01 0.82±0.02 0.93±0.01 319±18 587±50` | yes |
| Table 5 | Gaussian latent | `0.96±0.26 0.29±0.07 0.86±0.03 0.95±0.01 386±34 710±46` | `0.96±0.26 0.29±0.07 0.86±0.03 0.95±0.01 386±34 710±46` | yes |
| Table 5 | Dispersion head only | `0.71±0.13 0.29±0.01 0.68±0.02 0.87±0.01 223±6 412±22` | `0.71±0.13 0.29±0.01 0.68±0.02 0.87±0.01 223±6 412±22` | yes |
| Table 5 | Containment losses only | `0.96±0.11 0.27±0.01 0.80±<0.01 0.92±<0.01 304±9 559±4` | `0.96±0.11 0.27±0.01 0.80±<0.01 0.92±<0.01 304±9 559±4` | yes |
| Table 5 | No physics baseline | `1.63±0.39 0.52±0.15 0.80±0.03 0.93±<0.01 318±9 596±39` | `1.63±0.39 0.52±0.15 0.80±0.03 0.93±<0.01 318±9 596±39` | yes |

Numbers quoted in the text (rounded to the digits printed in the paper):

| Section | Statement | Recomputed | Printed in v20 | Match |
|---|---|---:|---|---|
| 4.1 | leeway track to reference centroid, train (km) | 3.4354 | 3.4 | yes |
| 4.1 | leeway track to reference centroid, validation (km) | 3.7522 | 3.8 | yes |
| 4.1 | leeway track to reference centroid, test (km) | 3.1057 | 3.1 | yes |
| 4.1 | mean drift of the reference centroid in 21 h (km) | 35.9604 | 36 | yes |
| 4.1 | split sizes train/val/test (recomputed 42/9/9) | 60.0000 | 42/9/9 | yes |
| Abstract, 5.1 | L-CEBM stage 2 centroid offset (km) | 0.6361 | 0.64 | yes |
| Abstract, 4.3 | B2 leeway ensemble centroid offset (km) | 1.2312 | 1.23 | yes |
| Abstract, 6 | L-CEBM stage 2 POC80 | 0.8160 | 0.82 | yes |
| Abstract, 6 | L-CEBM stage 2 POC95 | 0.9306 | 0.93 | yes |
| 6 | reference POC80 | 0.7812 | 0.78 | yes |
| 6 | reference POC95 | 0.9375 | 0.94 | yes |
| 5.1 | L-CEBM stage 1 A80 smaller than reference by (fraction, 'about a quarter') | 0.2551 | 0.26 | yes |
| 5.3 | reference A80 on validation (km2) | 471.4457 | 471 | yes |
| 5.3 | reference A80 on test (km2) | 328.7366 | 329 | yes |
| 5.4 | validation offset, L-CEBM stage 2 (km) | 1.0114 | 1.01 | yes |
| 5.4 | validation offset, Gaussian latent stage 2 (km) | 1.0584 | 1.06 | yes |
| 5.4 | validation ED_T, L-CEBM stage 2 (km) | 0.3583 | 0.36 | yes |
| 5.4 | validation ED_T, Gaussian latent stage 2 (km) | 0.3671 | 0.37 | yes |
| 5.2 | test scenario 0 centroid offset, seed 42 (km) | 0.3150 | 0.31 | yes |
| 5.2 | test scenario 4 centroid offset, seed 42 (km) | 0.6177 | 0.62 | yes |
| 5.2 | test scenario 1 centroid offset, seed 42 (km) | 0.1191 | 0.12 | yes |
| 5.2 | scenario 1 has the smallest offset of the nine test scenarios (seed 42) | 1.0000 | 1 | yes |
| 5.2 | test scenario 4 reference cloud, east-west extent (km) | 29.0744 | 29 | yes |
| 5.2 | test scenario 4 reference cloud, north-south extent (km) | 30.9718 | 31 | yes |
| 5.2 | test scenario 6: predicted / reference RMS endpoint spread, seed 42 ('about 30 % wider') | 1.2822 | 1.3 | yes |
| 5.2 | test scenario 7: predicted / reference RMS endpoint spread, seed 42 ('about 30 % wider') | 1.2990 | 1.3 | yes |
| 5.3 | containment at 300 km2, reference | 0.7711 | 0.77 | yes |
| 5.3 | containment at 300 km2, L-CEBM stage 2 (highest) | 0.8050 | 0.81 | yes |
| 5.3 | containment at 500 km2, B2 (lowest) | 0.8832 | 0.88 | yes |
| 5.3 | containment at 500 km2, Gaussian latent (highest) | 0.9213 | 0.92 | yes |
| 5.3 | range at 300 km2 runs from the reference to stage 2 | 0.0339 | ref min, s2 max | yes |
| 5.3 | range at 500 km2 runs from B2 to the Gaussian latent | 0.0381 | B2 min, Gaussian max | yes |
| 5.3 | containment at equal area differs by at most 0.04 | 0.0381 | <= 0.04 | yes |
| Fig. 4 | note l = 0.80: POC80, L-CEBM stage 2, seed 42 | 0.8438 | 0.84 | yes |
| Fig. 4 | note l = 0.80: A80, seed 42 (km2) | 341.1736 | 341 | yes |
| Fig. 4 | note l = 0.95: POC95, seed 42 | 0.9375 | 0.94 | yes |
| Fig. 4 | note l = 0.95: A95, seed 42 (km2) | 622.0099 | 622 | yes |
| 5.4 | L-CEBM: validation L_ED at epoch 100, mean of 3 seeds (km) | 6.0322 | 6.03 | yes |
| Fig. 5 | L-CEBM: final validation L_ED, mean of 3 seeds (km) | 6.3643 | 6.36 | yes |
| Fig. 5 | L-CEBM: final value range over seeds (km) | 0.9810 | 5.91-6.89 | yes |
| 5.4 | Gaussian latent: validation L_ED at epoch 100, mean of 3 seeds (km) | 5.7832 | 5.78 | yes |
| Fig. 5 | Gaussian latent: final validation L_ED, mean of 3 seeds (km) | 6.0173 | 6.02 | yes |
| Fig. 5 | Gaussian latent: final value range over seeds (km) | 1.5175 | 5.28-6.80 | yes |
| 5.4 | inference time, Gaussian latent, K = 128, 4 scenarios, 2 CPU cores (s) | 0.0554 | 0.06 | yes |
| 5.4 | inference time, L-CEBM, K = 128, 4 scenarios, 2 CPU cores (s) | 0.1044 | 0.10 | yes |
