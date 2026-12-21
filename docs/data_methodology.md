# Data methodology

## Parameter space and partitioning

The sampling intervals in `configs/market_parameters.yaml` describe plausible
but deliberately broad input ranges. They include negative rates, positive and negative
instantaneous return-variance shock correlation, and markets with a negative
Feller margin.

A scrambled Latin hypercube selects the eight market parameters. For each selected
market, a separate two-dimensional Latin hypercube generates relative strike and maturity.
This creates clusters of related contracts without sharing a market configuration between
training and evaluation partitions. The absolute strike equals spot times relative strike.

The demo produces 4,096 training contracts, 768 development contracts, 768 calibration
contracts, 1,024 holdout contracts and 1,024 confirmation contracts. The full profile
increases each partition independently. Both profiles use separate reproducible seed streams.
The stress sample uses another seed, fresh baseline parameter draws and explicit
market shocks.

The data generator calculates calls and puts in currency units and stores spot-normalised
calls for model estimation. It records market and contract identifiers, raw parameter
values and the Feller margin. The price function applies the same Fourier correction to
both option types. Put-call parity is therefore structural.

## Integrity and reproducibility

Run the generator from the repository root:

```bash
python -m research.generate_data --profile demo
```

The command saves one CSV per partition, a quality summary, parameter coverage,
a numerical benchmark table and a JSON manifest in `data/generated/`.
The manifest hashes the configurations and generated CSVs. The generator checks
group separation, duplicated identifiers, non-finite values, price bounds and
parity. A violation above the numerical tolerance stops generation for review.

In the initial demo run, all 7,680 contracts across 960 market groups passed
the quality checks. The minimum observed range coverage across the ten input
parameters and five partitions was 98.32%. The largest spot-normalised reference
bound discrepancy was approximately 2.90e-9, below the numerical tolerance
of 1e-7. Negative Feller margins occurred in all five partitions.

Use only the training and development files in model fitting and model selection.
Keep the calibration file for empirical uncertainty intervals, the holdout file for
validation and the confirmation file for the post-remediation assessment.

Synthetic valuations are conditional on the Heston specification. Real quotes,
transaction costs and market calibration data would introduce additional sources
of uncertainty.
