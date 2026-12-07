# Restricted field replay

This directory contains the field replay programs. The utility's meter data, logs, scenario ledgers, and result files are under restricted access. Researchers who obtain the data holder's approval can run these commands locally. The programs require meter inputs and save field outputs outside the repository checkout.

## Input and setup

Use a UTF-8 CSV with two columns. `timestamp` contains sorted, unique ISO 8601 local times without an offset. The replay uses Asia/Shanghai time. `net_kw` is the verified net active power in kW, positive for import and negative for export. Leave missing readings blank or omit their timestamps. The script preserves gaps and uses an idle action when it cannot assemble a forecast. Confirm timestamps, register direction and metering multipliers with the data holder before preprocessing.

The drivers use 30-minute measurements. For an authorized CSV of 15-minute readings, `prepare_meter.py` averages each pair of valid readings and leaves an incomplete pair missing. The standard commands use the repository's Python environment, a C++17 compiler, and available Linux CPU IDs. Pick distinct core IDs when assigning multiple workers. The installed solver and machine determine the measured latencies.

```bash
umask 077
F=experiments/field

# Substitute private paths and the authorized evaluation interval.
P=/path/outside/this/repository
INPUT="$P/net_30min.csv"
FIRST_MONTH=2003-04
MIDDLE_MONTH=2003-05
LAST_MONTH=2003-06
STOP_MONTH=2003-07

# Run this step only if the authorized input is at 15-minute resolution.
python "$F/prepare_meter.py" --input "$P/net_15min.csv" --out "$INPUT"

for month in "$FIRST_MONTH" "$MIDDLE_MONTH" "$LAST_MONTH"; do
    python "$F/replay_field_timing.py" --input "$INPUT" \
        --out "$P/timing_140_$month" --test-month "$month" \
        --paths 140 --budget .25 --repeats 2 --cores 0 1 2
done
python "$F/replay_field_timing.py" --input "$INPUT" \
    --out "$P/timing_400_$LAST_MONTH" --test-month "$LAST_MONTH" \
    --paths 400 --budget .25 --repeats 2 --cores 0 1 2
python "$F/analysis/summarize_timing.py" "$P"/timing_1* "$P"/timing_4* \
    --dest "$P/timing_summary" --draws 4000

python "$F/operation/replay_control.py" --input "$INPUT" \
    --test-start "$FIRST_MONTH" --test-stop "$STOP_MONTH" \
    --out "$P/operating" --paths 140 --cores 0 1 2
python "$F/operation/replay_control.py" --input "$INPUT" \
    --test-start "$FIRST_MONTH" --test-stop "$STOP_MONTH" \
    --out "$P/operating_one_second" --paths 140 --cores 0 1 2 --budget 1 --retry-budget 0
python "$F/operation/audit_certificates.py" --runs "$P/operating" \
    --previous-runs "$P/operating_one_second" --out "$P/certificate_audit.csv"
python "$F/analysis/summarize_operations.py" "$P/operating" --out "$P/operations.csv"
python "$F/analysis/summarize_operations.py" "$P/operating_one_second" --out "$P/operations_one_second.csv"
python "$F/analysis/tail_metrics.py" "$P/operating" "$P/tail"
python "$F/analysis/window_tail_offsets.py" "$P/operating" "$P/window_24h_tail_offsets.csv"

python "$F/operation/check_noon_formulation.py" --input "$INPUT" \
    --test-start "$FIRST_MONTH" --test-stop "$STOP_MONTH" --out "$P/independent_noon_aggregate.csv"
python "$F/operation/matched_risk.py" --input "$INPUT" \
    --test-start "$FIRST_MONTH" --test-stop "$STOP_MONTH" --out "$P/matched_risk" --cores 0 1 2
python "$F/tail_diagnostic/forecast_realized.py" --input "$INPUT" \
    --test-start "$FIRST_MONTH" --test-stop "$STOP_MONTH" --out "$P/forecast_realized" --cores 0 1 2 \
    --frozen-pairs "$P/matched_risk/private_pairs.csv"

python "$F/analysis/plot_field_case.py" "$P/operating" \
    --out "$P/illustrative_day.pdf" --summary "$P/illustrative_day.json"
```

If the paired compact run reports exactly one open dual-risk solve with its peak-only peer certified, the study's extensive-form follow-up can be run separately:

```bash
python "$F/operation/close_open_pair.py" --input "$INPUT" \
    --test-start "$FIRST_MONTH" --test-stop "$STOP_MONTH" --core 0 \
    --pairs "$P/matched_risk/private_pairs.csv" --out "$P/direct_followup.json"
```

Use fresh output directories and keep all field outputs, figures and summaries with the restricted records. The code expects a normalized CSV whose timestamps and instrument scale have been verified locally. Tail summaries report paired block-resampling intervals for block lengths supported by all included months. The audit compares optimization results within the declared numerical tolerance. Wall-clock measurements may change across hosts.
