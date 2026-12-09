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
