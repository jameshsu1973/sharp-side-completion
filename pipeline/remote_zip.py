"""Read single members of a remote split (multi-disk) zip via HTTP range requests.

WildRGB-D ships each category as a split zip (cup.z01, cup.z02, cup.z03, cup.zip) of up to
~140 GB. This reads the central directory once (cached locally) and then fetches only the
members we need, so evaluating on a few scenes costs MBs instead of 100+ GB.
"""
from __future__ import annotations

import pickle
import struct
import urllib.request
import zlib
from pathlib import Path

HF_URL = "https://huggingface.co/hongchi/wildrgbd/resolve/main/{}"


def _get(url: str, start: int, end: int) -> bytes:
    """Bytes [start, end] inclusive."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"range request not honoured ({r.status}) for {url}")
        data = r.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f"short read {len(data)} != {end - start + 1} from {url}")
    return data


def _size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Range"].split("/")[1])


class RemoteSplitZip:
    def __init__(self, part_names: list[str], cache_dir: Path):
        """part_names in disk order, e.g. ["cup.z01", "cup.z02", "cup.z03", "cup.zip"]."""
        self.urls = [HF_URL.format(p) for p in part_names]
        cache_dir.mkdir(parents=True, exist_ok=True)
        index = cache_dir / f"{part_names[-1]}.index.pkl"
        if index.exists():
            self.sizes, self.entries = pickle.loads(index.read_bytes())
        else:
            self.sizes = [_size(u) for u in self.urls]
            self.entries = self._read_central_directory()
            index.write_bytes(pickle.dumps((self.sizes, self.entries)))

    # ------------------------------------------------------------------ directory
    def _read_central_directory(self) -> dict[str, tuple]:
        last = self.urls[-1]
        tail = _get(last, self.sizes[-1] - 65536, self.sizes[-1] - 1)
        loc = tail.rfind(b"PK\x06\x07")  # zip64 EOCD locator
        if loc < 0:
            raise RuntimeError("zip64 locator not found")
        _, eocd_disk, eocd_off, _ = struct.unpack("<IIQI", tail[loc:loc + 20])
        rec = _get(self.urls[eocd_disk], eocd_off, eocd_off + 55)
        (sig, _, _, _, _, cd_disk, _, n_entries, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", rec)
        if sig != 0x06064B50:
            raise RuntimeError("bad zip64 EOCD")
        cd = self._read_span(cd_disk, cd_off, cd_size)

        entries, p = {}, 0
        for _ in range(n_entries):
            (sig, _, _, _, method, _, _, crc, csize, usize, nlen, xlen, clen, disk, _, _, lho) = \
                struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
            if sig != 0x02014B50:
                raise RuntimeError(f"bad central directory entry at {p}")
            name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
            # zip64 extra field: values present only for fields saturated at 0xFFFF(FFFF)
            q = 0
            while q + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    vals, r = extra[q + 4:q + 4 + hlen], 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if disk == 0xFFFF:
                        disk = struct.unpack("<I", vals[r:r + 4])[0]
                q += 4 + hlen
            entries[name] = (disk, lho, method, csize, usize, crc)
            p += 46 + nlen + xlen + clen
        return entries

    # ------------------------------------------------------------------ data
    def _read_span(self, disk: int, offset: int, length: int) -> bytes:
        """Read `length` bytes starting at (disk, offset), continuing into later parts."""
        out = bytearray()
        while length > 0:
            if offset >= self.sizes[disk]:
                disk, offset = disk + 1, offset - self.sizes[disk]
                continue
            n = min(length, self.sizes[disk] - offset)
            out += _get(self.urls[disk], offset, offset + n - 1)
            length -= n
            disk, offset = disk + 1, 0
        return bytes(out)

    def names(self) -> list[str]:
        return list(self.entries)

    def read(self, name: str) -> bytes:
        disk, lho, method, csize, usize, crc = self.entries[name]
        hdr = self._read_span(disk, lho, 30)
        if struct.unpack("<I", hdr[:4])[0] != 0x04034B50:
            raise RuntimeError(f"bad local header for {name}")
        nlen, xlen = struct.unpack("<HH", hdr[26:30])
        data_disk, data_off = disk, lho + 30 + nlen + xlen
        raw = self._read_span(data_disk, data_off, csize)
        if method == 0:
            data = raw
        elif method == 8:
            data = zlib.decompress(raw, -15)
        else:
            raise RuntimeError(f"unsupported compression {method} for {name}")
        if zlib.crc32(data) != crc or len(data) != usize:
            raise RuntimeError(f"CRC/size mismatch for {name}")
        return data
