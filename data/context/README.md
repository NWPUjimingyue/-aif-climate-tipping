# Climate records of the explorer's overview

Complete calendar years only. `python3 web/make_context.py` turns these files into `web/src/context.json`.

- `noaa_globaltemp_annual.csv`: global mean surface temperature anomaly (°C) relative to 1901–2000, NOAA National Centers for Environmental Information, NOAAGlobalTemp annual means, as distributed in the `GCAG` rows of https://github.com/datasets/global-temp (`data/annual.csv`), 1850–2025. The explorer shifts it to the 1850–1900 baseline.
- `maunaloa_co2_annual.csv`: annual mean CO2 mole fraction (ppm) at Mauna Loa, NOAA Global Monitoring Laboratory, as distributed in https://github.com/datasets/co2-ppm (`data/co2-annmean-mlo.csv`), 1959–2025.
- `gcb_world_fossil_co2.csv`: global CO2 emissions from fossil fuels and industry (Mt), Global Carbon Budget 2026, as compiled by Our World in Data in https://github.com/owid/co2-data (`owid-co2-data.csv`, column `co2`, country `World`), 1850–2025. Licence CC BY 4.0.

Retrieved December 2026.
