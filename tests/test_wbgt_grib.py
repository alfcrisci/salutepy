"""wbgt_from_grib on a synthetic GRIB2 with the MOLOCH variables."""

import numpy as np
import pandas as pd
import pytest

from salutepy.indices.misc import reducewind
from salutepy.indices.wbgt_fast import wbgt_liljegren
from salutepy.pipeline.wbgt_grib import wbgt_from_grib

from .test_raster import _write_grib2, synthetic


def test_wbgt_from_grib(tmp_path):
    pytest.importorskip("cfgrib")
    ds = synthetic(nt=1).isel(time=0)
    f = tmp_path / "mol.grb2"
    when = pd.Timestamp(ds.time.values).to_pydatetime()
    # 2t, 2d, 10u, 10v e radiazione globale (ssrd come flusso: paramId 169 non va, uso dswrf di NCEP? -> uso 260087 sdswrf)
    _write_grib2(f, [(167, 2, "heightAboveGround", ds.t2m.values), (168, 2, "heightAboveGround", ds.d2m.values),
                     (165, 10, "heightAboveGround", ds.u10.values), (166, 10, "heightAboveGround", ds.v10.values),
                     (260087, 0, "surface", ds.sdswrf.values)], ds.latitude.values, ds.longitude.values, when)
    out = wbgt_from_grib(f, timesteps=None, workers=2)
    t = ds.t2m.values - 273.15
    td = ds.d2m.values - 273.15
    w2 = reducewind(np.hypot(ds.u10.values, ds.v10.values))
    lat, lon = np.meshgrid(ds.latitude.values, ds.longitude.values, indexing="ij")
    exp = wbgt_liljegren(t, td, w2, ds.sdswrf.values, np.datetime64(when, "s"), lon, lat, hour=True,
                         solar_time_correction=True, pair=1013.25)
    np.testing.assert_allclose(out.wbgtsun.values[0], exp["data"], atol=1e-4)
    np.testing.assert_allclose(out.wbgtsha.values[0], 0.7 * exp["Tnwb"] + 0.3 * t, atol=1e-4)
    assert out.attrs["pair_hPa"] == 1013.25
    assert out.attrs["solar_time_correction"] == "True"
    # time_mode="r" resta a 1010 hPa come HeatStress / script R operativo
    out_r = wbgt_from_grib(f, timesteps=None, workers=2, time_mode="r")
    assert out_r.attrs["pair_hPa"] == 1010.0
    assert out_r.attrs["solar_time_correction"] == "False"

    # GRIB (time_mode="valid") e indici_tif danno lo stesso WBGT se al TIF si passa la vera altezza del sole
    from salutepy.indices.wbgt_fast import _date_parts, cal_zenith, dewp2hurs_scalar
    from salutepy.raster.indici_tif import calcola

    y, doy, hr = _date_parts(np.datetime64(when, "s"), t.shape)
    elev = 90 - np.vectorize(lambda lo, la: cal_zenith(y[0], doy[0], hr[0], lo, la, True, True))(lon, lat)
    g = out.isel(valid_time=0)                 # ingressi come decodificati dal GRIB
    rh = np.vectorize(dewp2hurs_scalar)(g.ta2m.values, g.td2m.values)
    tif = calcola(g.ta2m.values, rh, g.wind10m.values, g.solar.values, elev, wind_height=10)
    np.testing.assert_allclose(tif["wbgtsun"], out.wbgtsun.values[0], atol=1e-6)
    np.testing.assert_allclose(tif["wbgtsha"], out.wbgtsha.values[0], atol=1e-6)
    np.testing.assert_allclose(tif["tglob"], out.tglob.values[0], atol=1e-6)


def test_meteosalute_nc_wbgt_options(tmp_path):
    """compute_step (meteosalute_nc, icon_moloch.py): WBGT con sole vero e 1013.25 hPa in "valid",
    oppure come lo script R _fix (HeatStress) con pair=1010 e solar_time_correction=False."""
    pytest.importorskip("cfgrib")
    from salutepy.pipeline.meteosalute_nc import compute_step
    from salutepy.raster.io import open_raster

    ds0 = synthetic(nt=1).isel(time=0)
    f = tmp_path / "mol.grb2"
    when = pd.Timestamp(ds0.time.values).to_pydatetime()
    _write_grib2(f, [(167, 2, "heightAboveGround", ds0.t2m.values), (168, 2, "heightAboveGround", ds0.d2m.values),
                     (165, 10, "heightAboveGround", ds0.u10.values), (166, 10, "heightAboveGround", ds0.v10.values),
                     (260087, 0, "surface", ds0.sdswrf.values)], ds0.latitude.values, ds0.longitude.values, when)
    ds = open_raster(f)
    run = np.datetime64(when, "s")
    for kw in ({}, {"pair": 1010.0, "solar_time_correction": False}):
        o, *_ = compute_step(ds, run, 1, time_mode="valid", first_step=1, workers=1, **kw)
        ref = wbgt_from_grib(ds, valid_time=run, time_mode="valid", workers=1, **kw)
        ref = ref.isel(valid_time=0).sortby("latitude", ascending=False)
        np.testing.assert_allclose(o["wbgtsun"], ref.wbgtsun.values.ravel())
        assert ref.attrs["pair_hPa"] == kw.get("pair", 1013.25)
        assert ref.attrs["solar_time_correction"] == str(kw.get("solar_time_correction", True))
    o_new, *_ = compute_step(ds, run, 1, time_mode="valid", first_step=1, workers=1)
    o_old, *_ = compute_step(ds, run, 1, time_mode="valid", first_step=1, workers=1, pair=1010.0,
                             solar_time_correction=False)
    assert not np.allclose(o_new["wbgtsun"], o_old["wbgtsun"])
