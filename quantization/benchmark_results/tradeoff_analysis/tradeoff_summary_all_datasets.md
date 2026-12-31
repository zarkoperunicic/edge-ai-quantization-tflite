# Sumarna analiza kompromisa

## Dataset A

Pareto-optimalne varijante prema accuracy i p95 latenciji: FP16 PTQ, INT8 full PTQ.

| Varijanta | Accuracy (%) | Razlika u tacnosti (pp) | p95 (ms) | Peak RAM (MB) | Model size (MB) | Zadovoljava kriterijum kvaliteta | Pareto-optimalna | Tumacenje |
|---|---:|---:|---:|---:|---:|---|---|---|
| FP32 TFLite | 98.96 | 0.00 | 4.45 | 360.1 | 8.47 | da, u strozem okviru | ne | Referentna FP32 varijanta za poredjenje. |
| FP16 PTQ | 98.96 | 0.00 | 4.34 | 383.3 | 4.26 | da, u strozem okviru | da | Pareto varijanta bez pada accuracy, ali sa manjom ustedom memorije. |
| INT8 dynamic | 98.84 | -0.12 | 93.34 | 375.7 | 2.39 | da, u strozem okviru | ne | Dominirana zbog izrazito losije p95 latencije. |
| INT8 full PTQ | 98.72 | -0.24 | 3.56 | 363.7 | 2.59 | da, u strozem okviru | da | Najbrza Pareto varijanta uz mali pad accuracy i malu velicinu modela. |

## Dataset B

Pareto-optimalne varijante prema accuracy i p95 latenciji: INT8 full PTQ, QAT INT8.

| Varijanta | Accuracy (%) | Razlika u tacnosti (pp) | p95 (ms) | Peak RAM (MB) | Model size (MB) | Zadovoljava kriterijum kvaliteta | Pareto-optimalna | Tumacenje |
|---|---:|---:|---:|---:|---:|---|---|---|
| FP32 TFLite | 89.44 | 0.00 | 4.79 | 362.8 | 8.47 | da, u strozem okviru | ne | Referentna FP32 varijanta za poredjenje. |
| FP16 PTQ | 89.44 | 0.00 | 4.41 | 385.4 | 4.26 | da, u strozem okviru | ne | Kompromis postoji, ali nije medju najboljim Pareto tackama. |
| INT8 dynamic | 88.89 | -0.55 | 90.80 | 377.4 | 2.39 | da, u strozem okviru | ne | Dominirana zbog izrazito losije p95 latencije. |
| INT8 full PTQ | 88.61 | -0.83 | 3.57 | 365.8 | 2.59 | da, u strozem okviru | da | Najbrza Pareto varijanta uz mali pad accuracy i malu velicinu modela. |
| QAT INT8 | 90.00 | 0.56 | 3.58 | 359.7 | 2.59 | da, u strozem okviru | da | Pareto varijanta sa najboljim odnosom accuracy i p95 latencije. |
