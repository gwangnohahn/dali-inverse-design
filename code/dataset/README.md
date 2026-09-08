# Benchmark datasets

This folder holds the three benchmark datasets used to build the emulator oracles.
They originate from third parties; please cite the original sources listed below.

| File | Dataset | Source | Included here? |
|---|---|---|---|
| `steel_fatigue.xlsx` | Steel Fatigue Strength (SFS, n = 437) | Agrawal et al., *Integr. Mater. Manuf. Innov.* 3 (2014) 90–108 (data originally from the NIMS MatNavi fatigue database) | **No** (redistribution restricted; see below) |
| `methane_conv.xlsx` | Non-Oxidative Methane Conversion (NOMC, n = 575) | S.W. Lee et al., *Chem. Eng. J.* 481 (2024) 148286; data compiled from the paper's Supplementary Information | **No** (closed-access source; see below) |
| `power_plant.xlsx` | Combined Cycle Power Plant (CCPP, n = 9,568) | Tüfekci, *Int. J. Electr. Power Energy Syst.* 60 (2014) 126–140; UCI Machine Learning Repository | Yes (with attribution) |

## Obtaining `steel_fatigue.xlsx`

The SFS dataset is not redistributed here because the original NIMS MatNavi terms
restrict redistribution. To reproduce our experiments:

1. Obtain the fatigue dataset as described in Agrawal et al. (2014) — the 437-point
   composition/processing table with fatigue strength.
2. Save it as `code/dataset/steel_fatigue.xlsx` with the same column layout used in
   `util/data.py`.
3. Verify the file matches the version used in the paper:

```
sha256sum code/dataset/steel_fatigue.xlsx
# expected: ccadbbae21de433e7f5a384a1028d2a90df7100d2d3c4ac65818db4697c61930
```

## Obtaining `methane_conv.xlsx`

The NOMC dataset is not redistributed here because the source article is
closed-access and grants no redistribution license. To reproduce our experiments:

1. Obtain the reaction table (575 rows: R1/R2 temperature, flow, and conversion
   targets) from the Supplementary Information of S.W. Lee et al., *Chem. Eng. J.*
   481 (2024) 148286, https://doi.org/10.1016/j.cej.2023.148286.
2. Save it as `code/dataset/methane_conv.xlsx` with the column layout used in
   `util/data.py`.
3. Verify the file matches the version used in the paper:

```
sha256sum code/dataset/methane_conv.xlsx
# expected: 13c703162c75d90d18e17d96caae8d9b7a1502e6d626db224ba1dee42e899306
```

The synthetic benchmark (Section 7 of the SI) does not require any of these files.
