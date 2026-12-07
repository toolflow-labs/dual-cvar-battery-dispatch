# Frozen public benchmark records

These CSVs are projections of the archived public benchmark runs on the
published UMass, CoSSMic and Ausgrid sources. The released columns retain the
benchmark identities, cutoff, certification flag, numerical bracket and time
needed to recompute the reported comparisons. The records omit meter values,
battery trajectories, candidate plans and vector-valued scenario arrays.
Original meter archives are linked in [DATA.md](../DATA.md).

`warm_main.csv`, `warm_repeat.csv` and `warm_strong.csv` identify the original,
repeat and cross-period strengthened CoSSMic tests. Warm-start coverage uses
only steps after the first issue in an episode. `umass_reduction.csv` contains
both exact and scenario-reduced arms paired on all 19 original UMass windows.
`ausgrid_legacy_100.csv` retains the older aggregate comparator's timing
results. The input for that comparator was an archived upstream forecast.

Use `../reproduce.sh verify` from this directory to recompute the archived
coverage and full-path score comparisons. Use the fresh-run commands in
[README.md](../README.md) for a new hardware-specific timing measurement.
