"""Merge deterministically assigned job ranges, keeping complete audited groups."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import pandas as pd

from run_regimes import ARMS, KEYS, build_panel, jobs_for, summarize


def manifest(source):
    return json.loads(source.with_name(source.stem + "_manifest.json").read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def groups(source):
    frame = pd.read_csv(source)
    assert not frame.duplicated(KEYS + ["method"]).any()
    return frame.groupby(KEYS, sort=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", type=Path, required=True)
    p.add_argument("--tail", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    ref, tail = manifest(args.prefix), manifest(args.tail)
    for name in ("regimes", "schedule", "samples_per_regime", "arms", "highs", "numpy", "kernels"):
        assert ref[name] == tail[name], name
    ref_windows = args.prefix.with_name(args.prefix.stem + "_windows.csv")
    tail_windows = args.tail.with_name(args.tail.stem + "_windows.csv")
    assert digest(ref_windows) == digest(tail_windows)
    panel, _ = build_panel(ref["samples_per_regime"] // 6)
    jobs = jobs_for(tuple(ref["regimes"]), panel, ref["schedule"])
    assert len(jobs) == ref["tasks"]
    split, stop = tail["job_range"]
    assert stop == len(jobs) and stop - split == tail["tasks"]
    prefix_groups, tail_groups = groups(args.prefix), groups(args.tail)
    records = []
    for index, (sample, case, state, repeat, budget, order) in enumerate(jobs):
        key = sample, case[0], case[1], state, repeat, budget
        table = prefix_groups if index < split else tail_groups
        source = ref if index < split else tail
        observed = table.get_group(key).sort_values("order")
        assert len(observed) == len(ARMS) and tuple(observed.method) == order
        assert observed.cpu.nunique() == 1 and int(observed.cpu.iloc[0]) in source["cpu"]
        for kind in ("end", "cutoff"):
            assert observed[f"{kind}_lower"].max() <= observed[f"{kind}_upper"].min() + 1e-4
        records.append(observed)
    result = pd.concat(records, ignore_index=True)
    assert len(result) == len(jobs) * len(ARMS) and not result.duplicated(KEYS + ["method"]).any()
    result.to_csv(args.out, index=False)
    summarize(result).to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)
    merged = dict(ref, cpu=sorted(set(ref["cpu"]) | set(tail["cpu"])),
                  shards=[dict(source=args.prefix.name, range=[0, split], cpu=ref["cpu"], sha256=digest(args.prefix)),
                          dict(source=args.tail.name, range=[split, stop], cpu=tail["cpu"], sha256=digest(args.tail))],
                  window_sha256=digest(ref_windows))
    args.out.with_name(args.out.stem + "_manifest.json").write_text(json.dumps(merged, indent=2) + "\n")
    print(f"{len(result)} rows, {split}+{stop - split} matched jobs from verified disjoint ranges")


if __name__ == "__main__":
    main()
