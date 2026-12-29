"""The satellite pixels are the station's, and partial reads give NOAA's exact pixels."""
import importlib.util

import h5py
import numpy as np
import pandas as pd
import pytest
from solar_uq import goes, paths

spec = importlib.util.spec_from_file_location("download_goes", paths.PROJECT_ROOT / "scripts/data/download_goes.py")
download_goes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_goes)

KEY = "ABI-L2-MCMIPF/2023/100/17/OR_ABI-L2-MCMIPF-M6_G16_s20231001700204_e20231001709526_c20231001710016.nc"


def test_station_pixels_match_pyproj():
    assert goes.site_pixel("uniandes") == (2458, 2763)
    assert goes.site_pixel("elpaso") == (2176, 2781)
    pyproj = pytest.importorskip("pyproj")
    p = pyproj.Proj(proj="geos", h=35786023.0, lon_0=-75.0, sweep="x", a=6378137.0, b=6356752.31414)
    for site, (lat, lon) in goes.COORDINATES.items():
        x, y = p(lon, lat)
        row, col = (0.151844 - y / 35786023.0) / 5.6e-5, (x / 35786023.0 + 0.151844) / 5.6e-5
        assert np.allclose(goes.latlon_to_pixel(lat, lon), (row, col), atol=1e-3)


def test_window_puts_the_station_at_its_centre_index():
    rows, cols = np.mgrid[goes.ROW0:goes.ROW0 + goes.SHAPE[0], goes.COL0:goes.COL0 + goes.SHAPE[1]]
    for site in goes.COORDINATES:
        for size in (16, 64, 256):
            w = goes.site_window(site, size)
            assert rows[w].shape == (size, size)
            assert (rows[w][size // 2, size // 2], cols[w][size // 2, size // 2]) == goes.site_pixel(site)
    with pytest.raises(ValueError):
        goes.site_window("elpaso", 700)


def test_region_reaches_upwind_of_the_stations():
    for site in goes.COORDINATES:
        r, c = goes.site_pixel(site)
        north, east = r - goes.ROW0, goes.COL0 + goes.SHAPE[1] - 1 - c
        assert min(north, east) * 2 > 0.015 * 3600 * (4 + 6)       # km; pixels are at least 2 km


def test_key_times():
    start, end, created = goes.key_times(KEY)
    assert start == np.datetime64("2023-04-10T17:00:20.400") and end == np.datetime64("2023-04-10T17:09:52.600")
    assert created == np.datetime64("2023-04-10T17:10:01.600")


def fake_noaa(tmp_path, monkeypatch, shuffle, lon0=-75.0):
    """A file laid out like NOAA's, served from disk in place of the bucket."""
    rng, path, truth = np.random.default_rng(0), tmp_path / "noaa.nc", {}
    r, c = slice(goes.ROW0, goes.ROW0 + goes.SHAPE[0]), slice(goes.COL0, goes.COL0 + goes.SHAPE[1])
    with h5py.File(path, "w") as f:
        for b in goes.BANDS:
            for q, (name, t, top) in enumerate((("CMI", "<i2", 4096), ("DQF", "i1", 5))):
                d = f.create_dataset(f"{name}_C{b:02d}", (5424, 5424), t, chunks=(226, 226), shuffle=shuffle,
                                     compression="gzip", fillvalue=-1)
                truth[q, b - 1] = rng.integers(-1, top, goes.SHAPE).astype(t)
                d[r, c] = truth[q, b - 1]
                for a, v in (("scale_factor", 0.1 * b), ("add_offset", b), ("_FillValue", -1)):
                    d.attrs[a] = np.array([v])
        for ax, e in (("x", -0.151844), ("y", 0.151844)):
            f.create_dataset(ax, (5424,), "<i2").attrs.update(add_offset=[e], scale_factor=[-5.6e-5 if ax == "y" else 5.6e-5])
        f.create_dataset("goes_imager_projection", ()).attrs["longitude_of_projection_origin"] = [lon0]
    raw = path.read_bytes()
    monkeypatch.setattr(goes, "fetch", lambda p, start=None, stop=None, tries=8: raw[start:stop])
    monkeypatch.setattr(goes, "list_day", lambda day: {102: (KEY, len(raw), 1)})
    monkeypatch.setattr(paths, "GOES_INDEX", tmp_path / "index")
    monkeypatch.setattr(paths, "GOES_REGION", tmp_path / "region")
    monkeypatch.setattr(paths, "GOES_SITES", tmp_path / "sites")
    return truth


@pytest.mark.parametrize("shuffle", [False, True])
def test_download_keeps_the_exact_pixels(tmp_path, monkeypatch, shuffle):
    truth, day = fake_noaa(tmp_path, monkeypatch, shuffle), pd.Timestamp("2023-04-10")
    assert download_goes.download_day((day, "sites"))[1::2] == (1, "")
    assert download_goes.download_day((day, "region"))[1::2] == (1, "")       # also checks the checksums
    ix = np.load(tmp_path / "index/2023/20230410.npz")
    assert ix["status"].tolist() == [int(k == 102) for k in range(144)] and np.allclose(ix["scale"][102], np.arange(1, 17) / 10)
    sites = np.load(tmp_path / "sites/2023/20230410.npz")
    with h5py.File(tmp_path / "region/2023/20230410.h5") as f:
        for (q, b), px in truth.items():
            assert np.array_equal(f[("cmi", "dqf")[q]][102, b], px)
            for s in goes.COORDINATES:
                assert np.array_equal(sites[s + ("", "_dqf")[q]][102, b], px[goes.site_window(s, 64)])
        assert (f["cmi"][101] == goes.FILL).all()


def test_unknown_layout_fails_the_day(tmp_path, monkeypatch):
    fake_noaa(tmp_path, monkeypatch, True, lon0=-89.5)
    assert "LayoutError" in download_goes.download_day((pd.Timestamp("2023-04-10"), "sites"))[3]
    assert not (tmp_path / "index").exists()
