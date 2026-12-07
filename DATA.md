# Public benchmark data

The public-data workflow downloads the exact source artifacts below and verifies their
SHA-256 digests before processing them. The final column identifies the data provider
and the terms of the linked source artifacts. The project does not redistribute
these original meter archives. An ordinary HTTPS download was sufficient for all four
files. No registration or credentials were needed to obtain those files.

| Benchmark and release | Direct download | Source and attribution |
| --- | --- | --- |
| UMass Smart* 2017 release, Home C | [HomeC-electrical.tar.gz](https://lass.cs.umass.edu/smarttraces/2017/HomeC-electrical.tar.gz) | University of Massachusetts Amherst [UMass Trace Repository](https://traces.cs.umass.edu/docs/traces/smartstar/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| UMass Smart* 2017 release, Home F | [HomeF-electrical.tar.gz](https://lass.cs.umass.edu/smarttraces/2017/HomeF-electrical.tar.gz) | University of Massachusetts Amherst [UMass Trace Repository](https://traces.cs.umass.edu/docs/traces/smartstar/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Open Power System Data Household Data, release 2020-04-15, 15-minute single-index CSV | [household_data_15min_singleindex.csv](https://data.open-power-system-data.org/household_data/2020-04-15/household_data_15min_singleindex.csv) | Open Power System Data, primary measurements by CoSSMic. [Versioned release](https://data.open-power-system-data.org/data/household_data/2020-04-15/) · [Versioned CC BY 4.0 metadata](https://data.open-power-system-data.org/household_data/2020-04-15/datapackage.json) |
| Ausgrid Solar home electricity data, half-hourly files for 2010–2013 | [Ausgrid_solar_home_data.zip](https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip) | Ausgrid, *Solar home electricity data*. [Dataset citation](https://doi.org/10.1080/14786451.2015.1100196) · [Preservation mirror](https://pierreh.eu/ausgrid-solar-data/) · [Original archive attribution, CC BY 3.0 Australia](https://creativecommons.org/licenses/by/3.0/au/) |

The Ausgrid download is an attributed preservation copy hosted by Pierre Haessig.
It includes the original Ausgrid data notes and matches the archive fingerprint
used in the study. The mirror reports that the original Ausgrid download is no
longer hosted at its former publisher location. See also the
[IEEE PES catalog entry](https://ieee-pes-data-sharing.org/datasets/detail/5795a399-f06e-4747-b518-cb9d961616a2).

## Download and build inputs

Run from the repository root in the Python environment described in the README.

```sh
python scripts/fetch_public_data.py all
```

For a browser download or an offline machine, save the four files above using the
shown basenames in a single directory and use:

```sh
python scripts/fetch_public_data.py all --offline --data-dir /path/to/downloads
```

Use `umass`, `cossmic`, or `ausgrid` in place of `all` to rebuild one source.
The default raw cache is `data/public_raw`. Keep the cache and generated inputs local.
The full download is approximately 196 MB before local preprocessing.

The checksums pin the original bytes. A matching filename by itself is insufficient.

| Source artifact | SHA-256 |
| --- | --- |
| `HomeC-electrical.tar.gz` | `955e31fa30ba733a850a1262442b13495748b32c9100d31804f90876c0e08783` |
| `HomeF-electrical.tar.gz` | `e2c214c5c9f02abbb82fffadc22b81dbb838ce1c708a4b761091736e96fb533d` |
| `household_data_15min_singleindex.csv` | `eca7dee5ac6e53373cd0209bc05ba3383cd860bfa5d5e995f74fa78db8857c58` |
| `Ausgrid_solar_home_data.zip` | `5a766f52b6c8b3b72730380f4422e478934bc94640a4b089dd0e0e3c055c5d82` |

## Transformations and scope

- The UMass transformation uses the 2016 one-minute consumption and solar
  channels from Home C meter 1 and Home F meter 3. It keeps full 1,440-minute
  dates, applies the four Home F day exclusions from the frozen benchmark,
  and restores the original minute-series export precision.
- The CoSSMic transformation retains UTC timestamps, the provider interpolation
  flags, and the import, export and solar columns for homes 3, 4 and 6.
  The scenario scripts difference the cumulative counters, require observed
  plausible endpoints, and pair complete adjacent quarter-hours.
- The Ausgrid transformation parses the original meter-day rows, retains the
  provider-local standard clock, converts half-hour energy to average power,
  and reapplies the fixed 50-home aggregate and the provider quality mask.
  The public household selection scripts also read the original archive.
- The older auxiliary Ausgrid comparator used a frozen upstream 100-path
  forecast, separate from the reconstructions above. The published meter
  data and these scripts do not reconstruct that upstream forecast.
- The transformer field measurements and field-derived inputs are restricted
  and are outside the public-data workflow. Access to the field measurements
  is subject to approval by the data provider.
