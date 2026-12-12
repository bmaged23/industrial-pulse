# Data card: NASA C-MAPSS turbofan degradation (FD001 to FD004)

[Back to the main README](../../README.md)

![The simulated engine and its sensors](../images/engine/turbofan_sensors.png)

- **What:** simulated run-to-failure engine data. Per cycle: 3 operating settings and 21 sensors. Four subsets differ in operating conditions (1 or 6) and fault modes (1 or 2).
- **Source:** NASA PCoE data repository, Zenodo record 15346912 (`CMAPSSData.zip`, MD5 `79a22f36e80606c69d0e9e4da5bb2b7a`, SHA-256 in `docs/development/status.md`). Raw files are not committed.
- **Important:** the data is simulated. Results are a research prototype and say nothing about real engines.
- **Size (engines train/test):** FD001 100/100, FD002 260/259, FD003 100/100, FD004 249/248 (the archive readme and the specification list 248/249; the parser asserts the actual counts).
- **Validation checks:** no cycle gaps, duplicates or non-finite values. Near-constant sensors on train: FD001 `sensor_01, 05, 10, 16, 18, 19`; FD003 `sensor_01, 05, 16, 18, 19`; none in FD002/FD004.
- **Split:** `split-eb9be29b4747`, seed 42, by engine, stratified by subset: 496 train / 106 validation / 107 holdout. The official test files are used only by an explicit `evaluate rul --split test`.
- **Targets:** RUL, capped at 125 for training tabular models. Validation endpoints are 5 seeded truncation cutoffs per validation engine (true RUL at most 200), mirroring the truncated official test.
- **Licence and use:** NASA open data; check the Zenodo record for current terms before redistributing.
