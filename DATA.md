# Datasets

Three public benchmark datasets are used as oracles. CCPP is included under
`code/dataset/` with attribution (UCI Machine Learning Repository, CC BY 4.0);
**SFS and NOMC are not redistributed here** — SFS because the underlying NIMS
MatNavi terms restrict redistribution, NOMC because the source article is not
open access and grants no redistribution license. See `code/dataset/README.md`
for how to obtain and verify both files (SHA-256 checksums provided). The original sources below
are authoritative and should be cited when reusing the data. Each emulator is an XGBoost regressor trained on
the corresponding dataset (8:2 train/test split).

## SFS — Steel Fatigue Strength (`steel_fatigue.xlsx`, not included — see code/dataset/README.md)
- 437 samples. Design variables: C, Si, Mn, Ni, Cr.
- Source: A. Agrawal et al., "Exploration of data science techniques to predict fatigue
  strength of steel from composition and processing parameters," *Integr. Mater. Manuf.
  Innov.* 3 (2014) 90–108. https://doi.org/10.1186/2193-9772-3-8
  (Underlying data: NIMS MatNavi fatigue dataset.)

## NOMC — Non-Oxidative Methane Conversion (`methane_conv.xlsx`, not included — see code/dataset/README.md)
- 575 samples. Design variables: R1/R2 temperature and flow.
- Source: S.W. Lee et al., "Carbon-efficient reaction optimization of nonoxidative direct
  methane conversion based on the integrated reactor system," *Chem. Eng. J.* 481 (2024)
  148286. https://doi.org/10.1016/j.cej.2023.148286
- Note: this dataset originates from a journal publication; if you redistribute it,
  verify the publisher's terms and cite the source above.

## CCPP — Combined Cycle Power Plant (`power_plant.xlsx`)
- 9,568 samples. Design variables: ambient temperature, vacuum, atmospheric pressure,
  relative humidity.
- Source: P. Tüfekci, "Prediction of full load electrical power output of a base load
  operated combined cycle power plant using machine learning methods," *Int. J. Electr.
  Power Energy Syst.* 60 (2014) 126–140. https://doi.org/10.1016/j.ijepes.2014.02.027
  (Also available from the UCI Machine Learning Repository: Combined Cycle Power Plant.)
