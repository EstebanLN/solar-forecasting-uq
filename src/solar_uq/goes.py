"""GOES-16 ABI fixed grid (full disk, 2 km) and partial reads of NOAA's public MCMIPF files.

The images are never resampled. NOAA stores each band as independent zlib-compressed chunks of
226 x 226 pixels; the region kept here is a whole number of chunks, so its bytes are NOAA's own.
"""
from __future__ import annotations

import http.client
import io
import re
import time
import zlib

import h5py
import numpy as np

from solar_uq.clearsky import STATIONS

BUCKET = "noaa-goes16.s3.amazonaws.com"
PRODUCT = "ABI-L2-MCMIPF"
BANDS = range(1, 17)
CHUNK = 226                                 # pixels per side of an HDF5 chunk
# Colombia north of the equator and what lies upwind of it: 0.0-16.7 N, 79.1-66.8 W. The trade winds
# come from the north-east, so both stations keep over 770 km to the north and to the east, more
# than a cloud travels at 15 m/s in the 4 h of history plus the longest horizon (540 km).
CHUNK_ROWS, CHUNK_COLS = range(8, 12), range(11, 14)
CHUNKS = [(r, c) for r in CHUNK_ROWS for c in CHUNK_COLS]
ROW0, COL0 = CHUNK_ROWS[0] * CHUNK, CHUNK_COLS[0] * CHUNK    # full-disk pixel of the region's corner
SHAPE = (len(CHUNK_ROWS) * CHUNK, len(CHUNK_COLS) * CHUNK)
FILL = -1
SLOTS = 144                                 # one full disk every 10 minutes

COORDINATES = {s: (d["latitude"], d["longitude"]) for s, d in STATIONS.items()}

# GOES-R Product User's Guide, volume 5, section 4.2.8
_H, _A, _B, _LON0 = 35786023.0 + 6378137.0, 6378137.0, 6356752.31414, -75.0
_STEP, _EDGE = 5.6e-5, 0.151844             # radians


def latlon_to_pixel(lat, lon) -> tuple:
    """Fractional (row, col) of points on the full disk, scalars or arrays; pixel centres are integers."""
    la, lo = np.radians(lat), np.radians(lon - _LON0)
    e2 = 1 - (_B / _A) ** 2
    phi = np.arctan((_B / _A) ** 2 * np.tan(la))
    r = _B / np.sqrt(1 - e2 * np.cos(phi) ** 2)
    sx, sy, sz = _H - r * np.cos(phi) * np.cos(lo), -r * np.cos(phi) * np.sin(lo), r * np.sin(phi)
    y, x = np.arctan(sz / sx), np.arcsin(-sy / np.sqrt(sx**2 + sy**2 + sz**2))
    return (_EDGE - y) / _STEP, (x + _EDGE) / _STEP


def site_pixel(site: str) -> tuple[int, int]:
    """(row, col) of the station on the full disk."""
    r, c = latlon_to_pixel(*COORDINATES[site])
    return round(r), round(c)


def site_window(site: str, size: int) -> tuple[slice, slice]:
    """Slices of the stored region for a size x size window with the station at index size // 2."""
    r, c = site_pixel(site)
    r, c = r - ROW0 - size // 2, c - COL0 - size // 2
    if min(r, c) < 0 or r + size > SHAPE[0] or c + size > SHAPE[1]:
        raise ValueError(f"a {size}-pixel window around {site} leaves the stored region")
    return slice(r, r + size), slice(c, c + size)


class LayoutError(Exception):
    """NOAA's file is organised in a way this module does not know."""


_conn: http.client.HTTPSConnection | None = None


def fetch(path: str, start: int | None = None, stop: int | None = None, tries: int = 8) -> bytes:
    """GET with a persistent connection; bytes [start, stop) of the object when given."""
    global _conn
    for k in range(tries):
        try:
            if _conn is None:
                _conn = http.client.HTTPSConnection(BUCKET, timeout=30)
            _conn.request("GET", path, headers={} if start is None else {"Range": f"bytes={start}-{stop - 1}"})
            r = _conn.getresponse()
            body = r.read()
            if r.status == (200 if start is None else 206) and (start is None or len(body) == stop - start):
                return body
            err = f"status {r.status}, {len(body)} bytes"
        except (OSError, http.client.HTTPException) as e:
            err = repr(e)
        if _conn is not None:
            _conn.close()
        _conn = None
        time.sleep(min(60, 2**k))
    raise OSError(f"{path}: {err}")


def list_day(day) -> dict[int, tuple[str, int, int]]:
    """slot (0-143, from the scan start) -> (key, bytes, files found). The newest file wins."""
    xml = fetch(f"/?list-type=2&prefix={PRODUCT}/{day:%Y/%j}/").decode()
    if "<IsTruncated>true" in xml:
        raise OSError(f"{day:%Y-%m-%d}: listing truncated")
    found: dict[int, list[tuple[str, str, int]]] = {}
    for key, size in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", xml):
        s, c = re.search(r"_s\d{7}(\d{4})\d{3}_e\d+_c(\d+)\.nc$", key).groups()
        found.setdefault(int(s[:2]) * 6 + int(s[2:]) // 10, []).append((c, key, int(size)))
    return {k: (max(v)[1], max(v)[2], len(v)) for k, v in sorted(found.items())}


def key_times(key: str) -> np.ndarray:
    """Scan start, scan end and file creation, as written in the file name (UTC, 0.1 s)."""
    out = []
    for s in re.search(r"_s(\d{14})_e(\d{14})_c(\d{14})\.nc$", key).groups():
        out.append(np.datetime64(f"{s[:4]}-01-01T{s[7:9]}:{s[9:11]}:{s[11:13]}.{s[13]}00", "ms")
                   + np.timedelta64(int(s[4:7]) - 1, "D"))
    return np.array(out)


class _Remote(io.RawIOBase):
    """Read-only file over HTTP ranges, for h5py to walk the metadata."""

    def __init__(self, path: str, size: int, block: int = 1 << 15):
        self.path, self.size, self.block, self.pos, self.cache = path, size, block, 0, {}

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        done = 0
        while done < n:
            k, off = divmod(self.pos + done, self.block)
            if k not in self.cache:
                self.cache[k] = fetch(self.path, k * self.block, min((k + 1) * self.block, self.size))
            part = self.cache[k][off:off + n - done]
            buf[done:done + len(part)] = part
            done += len(part)
        self.pos += n
        return n


def read_index(key: str, size: int, check_grid: bool = False) -> dict[str, np.ndarray]:
    """Where the region's chunks lie in the file, whether their bytes are shuffled before compression
    (they are since 2023), and the calibration of each band."""
    span = np.zeros((2, len(BANDS), len(CHUNKS), 2), "i8")          # (CMI | DQF, band, chunk, offset | bytes)
    scale, offset = np.zeros(len(BANDS), "f4"), np.zeros(len(BANDS), "f4")
    with h5py.File(_Remote("/" + key, size), "r") as f:
        shuffle = f["CMI_C01"].shuffle
        for i, b in enumerate(BANDS):
            for q, name in enumerate(("CMI", "DQF")):
                d = f[f"{name}_C{b:02d}"]
                if d.chunks != (CHUNK, CHUNK) or d.shape != (5424, 5424) or d.compression != "gzip" or d.shuffle != shuffle or d.fletcher32:
                    raise LayoutError(f"{key}: unexpected layout in {name}_C{b:02d}")
                for j, (r, c) in enumerate(CHUNKS):
                    info = d.id.get_chunk_info_by_coord((r * CHUNK, c * CHUNK))
                    if info.byte_offset is not None and info.size:
                        span[q, i, j] = info.byte_offset, info.size
            a = f[f"CMI_C{b:02d}"].attrs
            scale[i], offset[i] = a["scale_factor"][0], a["add_offset"][0]
            if int(a["_FillValue"][0]) != FILL:
                raise LayoutError(f"{key}: unexpected fill value")
        if check_grid:
            p = f["goes_imager_projection"].attrs
            for ax, edge in (("x", -_EDGE), ("y", _EDGE)):
                a = f[ax].attrs
                if abs(a["add_offset"][0] - edge) > 1e-6 or abs(abs(a["scale_factor"][0]) - _STEP) > 1e-9:
                    raise LayoutError(f"{key}: unexpected {ax} grid")
            if float(np.ravel(p["longitude_of_projection_origin"])[0]) != _LON0:
                raise LayoutError(f"{key}: unexpected projection")
    return {"span": span, "scale": scale, "offset": offset, "shuffle": np.bool_(shuffle)}


def read_chunks(key: str, span: np.ndarray, shuffle: bool) -> list[tuple[tuple[int, int, int], bytes, np.ndarray]]:
    """((CMI | DQF, band, chunk), compressed bytes, pixels). Chunks close in the file share a request;
    zlib's own checksum rejects any corrupted chunk."""
    want = sorted((int(span[i][0]), int(span[i][1]), i) for i in np.ndindex(span.shape[:3]) if span[i][1])
    out, k = [], 0
    while k < len(want):
        j, end = k, want[k][0] + want[k][1]
        while j + 1 < len(want) and want[j + 1][0] - end < 1 << 15:
            j += 1
            end = max(end, want[j][0] + want[j][1])
        start = want[k][0]
        body = fetch("/" + key, start, end)
        for off, n, i in want[k:j + 1]:
            raw = body[off - start:off - start + n]
            px = np.frombuffer(zlib.decompress(raw), "u1")
            if i[0] == 0:
                px = (np.ascontiguousarray(px.reshape(2, -1).T) if shuffle else px).view("<i2")
            else:
                px = px.view("i1")
            px = px.reshape(CHUNK, CHUNK)
            out.append((i, raw, px))
        k = j + 1
    return out


def to_physical(counts: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """float32 values of int16 counts shaped (..., band, row, col); scale and offset are (..., band)."""
    return counts.astype(np.float32) * scale[..., None, None] + offset[..., None, None]
