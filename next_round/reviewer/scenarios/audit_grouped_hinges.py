"""Check the signed-power breakpoint compression and its analytic error bound."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def audit(knots, mass, width, power, queries):
    bins = np.floor((knots + power) / width).astype(int)
    inside = (knots > -power) & (knots < power)
    unchanged = ~inside
    absolute = np.maximum(queries[:, None] - knots[None, :], 0.)
    values = absolute @ mass
    approx = absolute[:, unchanged] @ mass[unchanged]
    max_slack = 0.
    bound = 0.
    for index in np.unique(bins[inside]):
        group = inside & (bins == index)
        total = mass[group].sum()
        center = knots[group] @ mass[group] / total
        approx += total * np.maximum(queries - center, 0.)
        max_slack = max(max_slack, np.maximum(center - knots[group], 0.) @ mass[group])
        bound = max(bound, total * width / 4.)
    slack = values - approx
    assert slack.min() >= -1e-9
    assert slack.max() <= max_slack + 1e-9 <= bound + 2e-9
    return slack.max(), max_slack, bound, slack.min()


def main():
    rng = np.random.default_rng(19270662)
    checks = []
    for path in sorted((HERE / "panel").glob("*.npz")):
        if not path.stem.endswith("_800") or not path.stem.startswith(("raw_", "ausgrid_")):
            continue
        with np.load(path, allow_pickle=False) as data:
            paths = data["panel"]
            limits = data["limit"] if "limit" in data.files else np.full(len(paths), 85.)
        for index in np.linspace(0, len(paths)-1, 9).round().astype(int):
            for stage in (0, 7, 16, 32, 47):
                loads = paths[index, :, stage]
                tail = np.zeros(len(loads))
                chosen = rng.choice(len(loads), size=40, replace=False)
                tail[chosen] = 1./len(chosen)
                coefficients = np.r_[4.4/len(loads) + 3.*tail, 4./len(loads) + 3.*tail]
                knots = np.r_[-loads, limits[index]-loads]
                points = np.r_[0., -100., 100., rng.uniform(-100., 100., 96)]
                for width in (.25, .5, 1., 2.):
                    observed, maximum, bound, min_slack = audit(knots, coefficients, width, 100., points)
                    checks.append(dict(sample=path.stem, index=index, stage=stage, width=width,
                                       max_observed=observed, exact_stage_maximum=maximum,
                                       simple_bound=bound, minimum_observed=min_slack))
    data = pd.DataFrame(checks)
    data.to_csv(HERE / "results/hinge_compression_audit.csv", index=False)
    print(f"{len(data)} stage-width groups; min slack {data.minimum_observed.min():g}; "
          f"max exact single-stage compression loss {data.exact_stage_maximum.max():g}", flush=True)


if __name__ == "__main__":
    main()
