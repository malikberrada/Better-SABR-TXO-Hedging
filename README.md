# Better-SABR TXO Hedging

Better-SABR 0.10.0 chooses a TX futures position and a hedge option for each TAIEX index option (TXO). On reserved strikes, it **outperformed classical SABR delta-vega hedging at both tested horizons and all 123 Bartlett variants at one session**. At two sessions it beat 119 of the 123 Bartlett variants and its RMSE was 0.2456% above the best variant.

## After-fee hedging results

RMSE is expressed in basis points of the entry forward. A positive gain means a smaller RMSE for Better-SABR. Each row compares portfolios on the same target contracts, with the same entry and exit conventions and fees.

| Benchmark | Holding period | Paired hedges | Better-SABR RMSE | Benchmark RMSE | Relative gain | 95% bootstrap interval for gain |
|---|---|---:|---:|---:|---:|---:|
| Classical SABR delta-vega | 1 session | 850 | 97.3615 | 112.0263 | **+13.0905%** | +8.4222% to +18.1784% |
| Classical SABR delta-vega | 2 sessions | 649 | 117.0183 | 142.7613 | **+18.0322%** | +7.8686% to +25.0807% |
| Best of 123 Bartlett | 1 session | 28,119 | 53.3727 | 53.8974 | **+0.9735%** | −0.2886% to +1.3678% |
| Best of 123 Bartlett | 2 sessions | 23,755 | 53.5933 | 53.4620 | **−0.2456%** | −3.6102% to +1.7718% |

The **classical SABR** comparison uses the subset with complete option chains on both dates, from October 20 through December 4, 2026. The SABR smile is refitted with β = 0.5 on nonreserved strikes. The classical hedge uses the same hedge option and sizes it by the vega ratio. The full results also show what happens when SABR keeps the model’s option quantity or hedges with futures alone. [All eight comparisons](study/results/benchmarks.csv)

The **Bartlett** comparison covers January 2, 2019 through December 4, 2026. Every bootstrap draw resamples opening sessions in circular blocks of five and reselects the best of 123 competitors. Both intervals include zero, so this sample leaves the sign of the population gain uncertain. The historical period had already been examined during research.

## Reproduce the table

Use 64-bit CPython 3.12 in a virtual environment. From the repository root, install the pinned dependencies and run the audit.

```bash
python -m pip install -r requirements.txt
python -X utf8 reproduce.py --out reproduction
```

Once the dependencies are installed, the audit runs offline on CPU. It verifies the input hashes, rebuilds 64 quarterly selections, recomputes portfolios from after-fee cash flows, refits the classical SABR smiles and ranks the Bartlett controls from their archived daily squared errors. It writes `reproduction/benchmarks.csv` and exits successfully only if all eight comparisons match the reference within the published tolerance. [Windows, Linux, wheel builds and raw-data replay](REPRODUCTION.md)

## How the model selects a hedge

The target strike satisfies `(round(K) // 50) % 5 == 2` and is held out from calibration. At entry the rule chooses one of three liquid hedge options in the same series. It sells up to two hedge options per target and takes a signed normalized TX futures position of at most three. Positions are continuous ratios. The target is bought at the ask and liquidated at the bid. The hedge option is sold at the bid and repurchased at the ask. The TX leg trades on the side required by its sign. The simulation assumes those prices for its fractional positions.

The model ranks 206 candidate rules using matured outcomes from nonreserved strikes. At each quarter it selects up to three policy families. Their weighted votes pick a hedge contract and their agreed positions determine its size. Historical scores use reserved targets with the execution sides observed at both entry and liquidation. The comparison measures hedging error. [Frozen quarterly selections](study/evidence/selection.json) · [Data and execution conventions](DATA.md)

A separate rule selected after inspecting the historical results was frozen for the December 7, 2026 through December 3, 2027 window. Its prospective performance is pending. [Dated protocol and parameter hashes](study/prospectif/protocole.json)
