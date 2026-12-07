# Model and interpretation of the result files

## Battery and objective

| Quantity | Value in the benchmark |
|---|---|
| Horizon and step | 48 periods × 0.5 h. One shared deterministic charge/discharge plan is evaluated against the empirical future net-load paths. |
| Initial energy and terminal target | 50% of capacity for independent windows. For each rolling arm, the first energy state is then propagated separately. The terminal target is always 50% of capacity. |
| Feasible energies and efficiencies | 10–90% of capacity. Charging and discharging efficiencies are both 0.95. Simultaneous charging and discharging is excluded. |
| Power, energy (residential) | 2 kW, 4 kWh in physical residential units. The solver scales all flows and energies by 50, with battery settings 100 kW and 200 kWh. |
| Power, energy (Ausgrid) | 100 kW and 200 kWh. This is a virtual aggregate, with no internal network representation. |
| Purchase price | 1.5 model cost units/kWh from 17:00 inclusive to 21:00 exclusive, 1 otherwise, in the input time convention. |
| Export price | 0.2 model cost units/kWh. |
| Throughput charge and terminal penalty | 0.02 per kWh of AC-side charge plus discharge. Terminal energy distance is penalized by 0.05 per kWh. |
| Expected exchange-excursion charge | 4 model cost units/kWh of the sum of reverse energy and energy imported above the case reference. |
| Cumulative excursion CVaR | Weight 3 applied to the empirical 95% CVaR of the same total excursion energy across the horizon. |
| Early peak export CVaR | Weight 1.5 applied to the empirical 95% CVaR of the largest export power in periods 1–8. |
| Import reference for residential panels | 1.70 kW (85 in solver units) in the 400/800-path UMass and strict CoSSMic comparisons. The older 100-path UMass benchmark used 353.4 in solver units (7.068 kW). |
| Import reference for aggregate panels | 71.0301 kW in the quality-screened 400/800-path Ausgrid dataset, from the 95th percentile of eligible calibration net loads. The older 100-path numerical control used 353.4 kW. |

The excess-import term is a penalized reference, with no hard ceiling. The sell and buy prices, excursion and terminal coefficients, initial states and battery sizes are study settings. The terminal term is `0.05*abs(energy_after_final_time - capacity/2)`. Under the scaling of residential cases, the original objective and optimization absolute gap are in solver units. The simulations do not measure strong distribution-grid operating limits, physical battery wear or financial returns.

## Timing and bounds

- The independent-window clock is wall time from model assembly on the supplied path matrix through the return of the score and bound. A separate independent Python score checks model consistency beyond the timed region. For rolling episodes the clock includes scenario generation. Methods were rotated in order within matched cases. The two repeats at 0.25 s are not pooled for inference.
- `strict_certificate` requires timely return and `end_upper - end_lower <= max(0.002, 0.0001*abs(end_upper)) + 0.000003`. All issued windows count in the deadline denominator.
- `cutoff_upper` is the best verified feasible original objective available before the deadline. `cutoff_lower` is the best original lower bound available by the deadline and can be `-inf` if none was known. `end_*` fields refer to return even when the run has passed the cutoff. Approximate scenario selection can contribute a feasible upper bound after full-score reevaluation, and carries no original lower bound.
- The paired time ratio is subject/control for matched site, issue origin, scenario count, budget and repetition, restricted to pairs where both runs issued a certificate within budget. Dates are sampled as whole clusters in 3,000 bootstrap resamples. Multiple issues on the same date therefore do not count as independent bootstrap observations. For grouped CoSSMic panels the dates are local issue dates; UMass issue strings are the normalized local calendar retained in the input.
- Rolling elapsed-time ratios sum all six calls, including deadline misses, within a matched episode. An arm uses its own preceding feasible plan for its fallback and can reach a different subsequent SOC from the other arm. The fallback shifts the previous actions, appends an idle step and projects the resulting sequence onto its energy bounds. The first fallback when no previous plan exists is idle.
- The 800-path sets may contain overlapping historical blocks. The path count is the finite scenario-model size. The data issuance ledgers report distinct calendar dates and day-level effective counts where available.

## Selector and numerical validation

The compact control is single-thread HiGHS. Independent convex-combination LPs and short explicit-binary MILPs check chain lower bounds and reconstructed plan objectives. The compiled C++17 kernel is shared by the corresponding timing arms. The test for the scenario-reduction implementation independently enumerates all original assignment variables in small cases. The larger primary reduction comparison uses 10, 20 or 40 representatives for 100, 400 or 800 input paths. The effective limit for the selection objective uses the tolerance configured in the run command. The cutoff reports reevaluate selected policies on the same original paths and objective as the compact control.
