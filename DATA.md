# Data and execution

## Market observations

The securities covered are regular-session Taiwan Futures Exchange TAIEX options (TXO) and TAIEX futures (TX). The Securities and Futures Bureau, Financial Supervisory Commission, Executive Yuan, R.O.C., and the Taiwan Futures Exchange provide the daily data. Taiwan’s Open Government Data License 1.0 applies to the government catalogue datasets. The research code normalizes dates, expiries, contract sides and strikes and computes forwards and portfolio cash flows. The providers do not endorse this study. [Options dataset 11320](https://data.gov.tw/en/datasets/11320) · [Futures dataset 11319](https://data.gov.tw/en/datasets/11319) · [Open Government Data License 1.0](https://data.gov.tw/en/license)

The classical SABR exercise uses the normalized daily option chains and front futures observations. The dated source manifest records the government feeds, the archived observations from sam781201 and thomas500-wu, the expiry calendar and SHA-256 digests. A separate numerical test for the optional native engine uses 42 euro short-term rates from the European Central Bank, Frankfurt am Main, Germany, from January 2 through February 28, 2020. The rates enter that numerical test only. [Dated sources](study/reference/sabrcurve/data/sources.json) · [ECB series](https://data.ecb.europa.eu/data/datasets/EST/EST.B.EU000A2X2A25.WT) · [ECB attribution terms](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html)

For the long historical sample the public trade files contain research outputs for each position, including contract identifiers, normalized sizes, the parity-implied forward, signed unit cash flows after fees, and the realized hedging error. The raw-data command obtains the original monthly option and futures books directly from TAIFEX. SHA-256 digests pin those downloads and the price columns used at each horizon and entry month. This lets a reader verify the prices on both dates independently. [Exchange option archive](https://www.taifex.com.tw/enl/eng3/optDailyMarketView) · [Exchange futures archive](https://www.taifex.com.tw/enl/eng3/futDailyMarketView) · [Monthly file digests](study/reference/sabrcurve/data/durable_sources.json)

## Portfolio cash flow

A positive normalized futures position `h` sells TX. One target TXO has a multiplier of TWD 50 per index point and a TX future has a multiplier of TWD 200. The equivalent futures position is `h/4` per target option. The short hedge option quantity `q` is between zero and two.

| Leg | Opening and closing execution | Fee in index points |
|---|---|---|
| Long target TXO | Buy at the opening ask and sell at the closing bid | 0.8 + 0.001 × (buy + sell) |
| Short hedge TXO | Sell at the opening bid and buy at the closing ask | 0.8 + 0.001 × (sell + buy), multiplied by quantity |
| TX future | Short sells the opening bid and buys the closing ask. Long buys the opening ask and sells the closing bid. | 0.3 + 0.00002 × (entry + exit), multiplied by the absolute normalized position |

The fixed fees include a brokerage assumption. Error is net portfolio cash flow divided by the entry forward and multiplied by 10,000. RMSE is the square root of the mean squared error over the paired hedges. Relative gain is 100 × (1 − model RMSE / benchmark RMSE). The submission uses continuous positions and closing quotes. Order-book depth and partial fills are outside the execution model. [Fee schedules](https://www.taifex.com.tw/enl/eng4/feeSchedules?menuid1=12) · [Portfolio calculation](study/cashflows.py)

## Statistical evidence

The bootstrap uses 10,000 draws, seed 73091, circular blocks of five opening sessions, and all target options within each sampled session. The classical benchmark is fixed within a draw. For the optimized Bartlett comparison, each draw chooses the competitor with the smallest total squared error on that draw. Both one-sided 97.5% lower bounds must exceed a claimed common floor to pass the two-horizon test. Each Bartlett interval in the main table includes zero. The strike reservation and quarterly chronological fitting apply throughout the historical evaluation. Choosing the separate prospective candidate used the historical held-out scores. [Quarterly decision code](study/txo10/selection.py) · [Inference](study/txo10/analysis.py)
