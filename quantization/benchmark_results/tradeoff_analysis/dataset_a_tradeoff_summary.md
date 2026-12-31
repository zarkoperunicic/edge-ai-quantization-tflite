# Dataset A

Vrijednosti u tabeli predstavljaju aritmeticku sredinu preko dostupnih benchmark run-ova.
Pareto-optimalne varijante (accuracy maks., p95 min.): FP16 PTQ, INT8 full PTQ.
Za vizuelni prikaz koristi se grafik p95 latencije u odnosu na Razliku u tacnosti (pp).
Radi bolje citljivosti, iz Pareto grafickog prikaza izostavljena je varijanta INT8 dynamic, jer zbog izrazito visoke p95 latencije znacajno narusava preglednost skale. Ova varijanta je zadrzana u sumarnim tabelama i tekstualnoj interpretaciji rezultata.
Pored osnovne granice prihvatljivosti od -2 pp, u interpretaciji rezultata dodatna prednost daje se varijantama koje ostaju i unutar strozeg pozeljnog okvira od priblizno -1 pp.

| Varijanta | Accuracy (%) | Razlika u tacnosti (pp) | p95 (ms) | Peak RAM (MB) | Model size (MB) | Zadovoljava kriterijum kvaliteta | Pareto-optimalna | Tumacenje |
|---|---:|---:|---:|---:|---:|---|---|---|
| FP32 TFLite | 98.96 | 0.00 | 4.45 | 360.1 | 8.47 | da, u strozem okviru | ne | Referentna FP32 varijanta za poredjenje. |
| FP16 PTQ | 98.96 | 0.00 | 4.34 | 383.3 | 4.26 | da, u strozem okviru | da | Pareto varijanta bez pada accuracy, ali sa manjom ustedom memorije. |
| INT8 dynamic | 98.84 | -0.12 | 93.34 | 375.7 | 2.39 | da, u strozem okviru | ne | Dominirana zbog izrazito losije p95 latencije. |
| INT8 full PTQ | 98.72 | -0.24 | 3.56 | 363.7 | 2.59 | da, u strozem okviru | da | Najbrza Pareto varijanta uz mali pad accuracy i malu velicinu modela. |
