# Reference data

The generator creates synthetic contracts and market configurations under
a specified risk-neutral Heston model. All data are reproducible from the
parameter ranges, partition sizes and seeds in `configs/`.

```bash
python -m research.generate_data --profile demo --quantlib
```

Omit the optional QuantLib flag when using the core dependency set.
The generated directory is excluded from Git. It contains the five
partitions, numerical benchmark tables and a checksum manifest.
The reviewed aggregate quality and benchmark tables appear in `results/data/`.

Read [data methodology](../docs/data_methodology.md) before selecting a
partition for any model estimation or evaluation.
