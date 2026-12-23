# Changelog

## Unreleased

- `biometeo.js`, `wbgt_sun`: arguments were passed in the wrong order to `tglob_sphere` and
  `natural_wetbulb`, so the globe temperature never exceeded air temperature + 0.8 degC; `tglob_sphere` no
  longer returns NaN with strong wind and no sun. The Python WBGT is not affected.
- Vapour pressure deficit (`vpd`, hPa or kPa) in `salutepy.raster` and `indici_tif`;
  `indici_tif` computes `vpd`, `airtiwtl` and `airtwtl` without wind, radiation and sun elevation.
- WBGT of Liljegren from GRIB uses the same air pressure as `indici_tif` (1013.25 hPa instead of
  1010 hPa) in `raster.compute` and in `pipeline.wbgt_grib` with `time_mode="valid"`; with
  `time_mode="r"` (default of `meteosalute_nc`) it stays at 1010 hPa, as HeatStress and the
  operational R script. New `pair` argument and `--pair` option in `pipeline.wbgt_grib`.
- WBGT of Liljegren from GRIB uses the true sun position (hour angle with the longitude of each
  pixel and the equation of time, `solar_time_correction=True`) in `raster.compute` and in
  `pipeline.wbgt_grib` with `time_mode="valid"`, so it matches `indici_tif` given the real sun
  elevation; `time_mode="r"` keeps the HeatStress convention (longitude 0). New
  `--solar-time-correction / --no-solar-time-correction` option in `pipeline.wbgt_grib`.
- Wind for the WBGT of Liljegren always at 2 m: `raster.compute` now reduces the wind from 10 m
  (`wind_height` parameter, as `pipeline.wbgt_grib`, which gets `wind_height` / `--wind-height`, default 10).
  **Changed default:** `indici_tif` takes the input wind at 2 m (`--wind-height 2`); use
  `--wind-height 10` for wind at 10 m (in 0.3.0 the default was 10).
- `raster.compute` reduces the wind for each index as `indici_tif`: UTCI at 10 m, PET at 1.1 m,
  `mrt_globe` and WBGT at 2 m, from the dataset wind at `wind_height` (default 10 m, as in GRIB
  files); new `--wind-height` option of `python -m salutepy.raster`. **Changes PET and `mrt_globe`**,
  which before used the 10 m wind as it was.
- `pipeline.meteosalute_nc` (and `compute_step`, used by `icon_moloch.py`): `--time-mode valid` now
  computes the WBGT with the true sun and 1013.25 hPa (follows `wbgt_grib`); new `pair` /
  `solar_time_correction` arguments and `--pair`, `--solar-time-correction / --no-solar-time-correction`
  options (`--pair 1010 --no-solar-time-correction` = WBGT of the R script `meteosalute_op_dir_mol01.r`).
  The NetCDF files record `wbgt_pair_hPa` and `wbgt_solar_time_correction` in the global attributes.

## 0.3.0 (2026-11-25)

- `raster.indici_tif`: UTCI, PET, WBGT sun/shade, mean radiant and globe temperature and work-time
  loss from GeoTIFF rasters without date and time (sun elevation as input).
- `pipeline.meteosalute_nc`: the 42-variable hourly NetCDF files of Meteosalute from a MOLOCH GRIB2
  run, validated against an operational file; `--all` for every hour of the run.
- `pipeline.wbgt_grib`, `pipeline.meteosalute_wbgt_nc`, `pipeline.verifica_wbgt`: WBGT in sun and
  shade from GRIB, and comparison with NetCDF files produced in R.
- Compiled (numba) WBGT of Liljegren, PET, PMV and clothing insulation.
- Ports of the HeatStress indices; corrected THI and frostbite time.
- Mean radiant temperature from globe temperature with a 0.15 m globe by default.
- Bilingual README, CITATION.cff and Zenodo metadata.

## 0.2.0

- Parallel computation of the biometeo.js indices on GRIB, NetCDF and GeoTIFF (`salutepy.raster`).

## 0.1.0

- First port of the Meteosalute R pipeline.
