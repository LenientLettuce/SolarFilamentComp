"""Fetch only eligible image/mask members from the public Science Data Bank ZIP."""

import argparse
import csv
import re
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from verify_subsets import ROOT, Pair, day_from_digits, eligible, read_references

ARCHIVE_URL = "https://china.scidb.cn/download?fileId=951e66409424e2088f2f42562abf0e3a"
ARCHIVE_SIZE = 4720273868
GAP_BYTES = 512 * 1024
MAX_RANGE_BYTES = 8 * 1024 * 1024


class ArchiveIndex:
    """A seekable view of the already fetched ZIP64 central directory."""

    def __init__(self, path):
        self.data = path.read_bytes()
        self.start = ARCHIVE_SIZE - len(self.data)
        self.position = ARCHIVE_SIZE

    def seek(self, offset, whence=0):
        self.position = (0, self.position, ARCHIVE_SIZE)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, length=-1):
        start = self.position - self.start
        if start < 0:
            raise ValueError("The cached ZIP directory is incomplete")
        result = self.data[start:] if length < 0 else self.data[start:start + length]
        self.position += len(result)
        return result


def range_bytes(start, end):
    request = urllib.request.Request(ARCHIVE_URL, headers={
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://www.scidb.cn/",
        "Range": f"bytes={start}-{end - 1}",
    })
    expected_range = f"bytes {start}-{end - 1}/{ARCHIVE_SIZE}"
    with urllib.request.urlopen(request, timeout=40) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected_range:
            raise ValueError(f"Unexpected Science Data Bank response for {expected_range}")
        result = response.read()
    if len(result) != end - start:
        raise ValueError(f"Incomplete response for {expected_range}")
    return result


def date_of(stem):
    instrument = re.fullmatch(r"(?:bbso|kanz)_halph_f[a-z]_(\d{8})_\d{6}", stem)
    if instrument:
        return day_from_digits(instrument[1])
    huairou = re.fullmatch(r"s?HrHa(\d{6})\d+full[co]", stem)
    if huairou:
        return day_from_digits("20" + huairou[1])
    raise ValueError(f"Unrecognized observation name: {stem}")


def selected_pairs(entries, dates):
    groups = {"FL_image": {}, "FL_npy": {}}
    for info in entries:
        path = PurePosixPath(info.filename)
        if not info.is_dir() and path.parent.name in groups and path.parent.parent.name == "FL":
            group = groups[path.parent.name]
            if path.stem in group:
                raise ValueError(f"Duplicate archive member for {path.stem}")
            group[path.stem] = info
    images, masks = groups.values()
    common = sorted(images.keys() & masks.keys())
    pairs = [Pair(date_of(stem), images[stem].filename, masks[stem].filename) for stem in common]
    kaggle_dates = dates["kaggle_train"] | dates["kaggle_test"]
    low, high = min(kaggle_dates), max(kaggle_dates)
    selected = sorted((pair for pair in eligible(pairs, dates) if not low <= pair.day <= high),
                      key=lambda pair: (pair.day, pair.image))
    print(f"Solar Situation archive: {len(images)} images, {len(masks)} masks, "
          f"{len(common)} exact filename pairs, {len(selected)} date-eligible pairs.", flush=True)
    return selected


def make_ranges(entries, selected, central_start):
    offsets = sorted(entries, key=lambda info: info.header_offset)
    ends = {entry.header_offset: next_entry.header_offset
            for entry, next_entry in zip(offsets, offsets[1:])}
    ends[offsets[-1].header_offset] = central_start
    chunks = []
    for entry in offsets:
        if entry.filename not in selected:
            continue
        start, end = entry.header_offset, ends[entry.header_offset]
        if chunks and start - chunks[-1][1] <= GAP_BYTES and end - chunks[-1][0] <= MAX_RANGE_BYTES:
            old_start, _, members = chunks[-1]
            chunks[-1] = old_start, end, [*members, entry]
        else:
            chunks.append((start, end, [entry]))
    return chunks


def unpack_member(data, chunk_start, entry):
    offset = entry.header_offset - chunk_start
    if data[offset:offset + 4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP member header: {entry.filename}")
    filename_length, extra_length = struct.unpack_from("<HH", data, offset + 26)
    start = offset + 30 + filename_length + extra_length
    payload = data[start:start + entry.compress_size]
    if entry.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, -15)
    elif entry.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Unexpected ZIP compression type for {entry.filename}")
    if len(payload) != entry.file_size or zlib.crc32(payload) != entry.CRC:
        raise ValueError(f"ZIP member CRC or size mismatch: {entry.filename}")
    return payload


def fetch(chunk, output):
    start, end, members = chunk
    missing = []
    for entry in members:
        target = output / Path(entry.filename)
        if not target.is_file() or zlib.crc32(target.read_bytes()) != entry.CRC:
            missing.append((entry, target))
    if not missing:
        return len(members)
    for attempt in range(5):
        try:
            payload = range_bytes(start, end)
            for entry, target in missing:
                raw = unpack_member(payload, start, entry)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            return len(members)
        except (OSError, ValueError, zlib.error):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path,
                        default=ROOT / "transfer_datasets/solar_external/source_index/solar_v3_zip_index.bin")
    parser.add_argument("--output", type=Path, default=ROOT / "cache/solar_external/solar_situation_members")
    args = parser.parse_args()
    _, dates, _, _ = read_references()
    index = ArchiveIndex(args.index)
    with zipfile.ZipFile(index) as archive:
        entries = archive.infolist()
    pairs = selected_pairs(entries, dates)
    selected = {name for pair in pairs for name in (pair.image, pair.mask)}
    chunks = make_ranges(entries, selected, index.start)
    print(f"Fetching {len(selected)} members in {len(chunks)} byte ranges "
          f"({sum(end-start for start, end, _ in chunks):,} bytes).", flush=True)
    count = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, done in enumerate(pool.map(lambda chunk: fetch(chunk, args.output), chunks), 1):
            count += done
            if index % 10 == 0 or index == len(chunks):
                print(f"Verified {count} / {len(selected)} members", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "image", "mask"])
        writer.writerows((pair.day.isoformat(), pair.image, pair.mask) for pair in pairs)


if __name__ == "__main__":
    main()
