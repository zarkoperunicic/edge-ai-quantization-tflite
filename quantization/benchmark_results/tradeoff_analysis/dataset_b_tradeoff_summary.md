# Dataset B

Vrijednosti u tabeli predstavljaju aritmeticku sredinu preko dostupnih benchmark run-ova.
Pareto-optimalne varijante (accuracy maks., p95 min.): INT8 full PTQ, QAT INT8.
Za vizuelni prikaz koristi se grafik p95 latencije u odnosu na Razliku u tacnosti (pp).
Radi bolje citljivosti, iz Pareto grafickog prikaza izostavljena je varijanta INT8 dynamic, jer zbog izrazito visoke p95 latencije znacajno narusava preglednost skale. Ova varijanta je zadrzana u sumarnim tabelama i tekstualnoj interpretaciji rezultata.
Pored osnovne granice prihvatljivosti od -2 pp, u interpretaciji rezultata dodatna prednost daje se varijantama koje ostaju i unutar strozeg pozeljnog okvira od priblizno -1 pp.

| Varijanta | Accuracy (%) | Razlika u tacnosti (pp) | p95 (ms) | Peak RAM (MB) | Model size (MB) | Zadovoljava kriterijum kvaliteta | Pareto-optimalna | Tumacenje |
|---|---:|---:|---:|---:|---:|---|---|---|
| FP32 TFLite | 89.44 | 0.00 | 4.79 | 362.8 | 8.47 | da, u strozem okviru | ne | Referentna FP32 varijanta za poredjenje. |
| FP16 PTQ | 89.44 | 0.00 | 4.41 | 385.4 | 4.26 | da, u strozem okviru | ne | Kompromis postoji, ali nije medju najboljim Pareto tackama. |
| INT8 dynamic | 88.89 | -0.55 | 90.80 | 377.4 | 2.39 | da, u strozem okviru | ne | Dominirana zbog izrazito losije p95 latencije. |
| INT8 full PTQ | 88.61 | -0.83 | 3.57 | 365.8 | 2.59 | da, u strozem okviru | da | Najbrza Pareto varijanta uz mali pad accuracy i malu velicinu modela. |
| QAT INT8 | 90.00 | 0.56 | 3.58 | 359.7 | 2.59 | da, u strozem okviru | da | Pareto varijanta sa najboljim odnosom accuracy i p95 latencije. |
