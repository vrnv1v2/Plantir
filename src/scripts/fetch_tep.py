"""Download the Rieth et al. (2017) Tennessee Eastman data and cut the slice FaultLab ships.

    python scripts/fetch_tep.py --list        # file names and sizes, no download
    python scripts/fetch_tep.py               # download (if needed) and convert
    python scripts/fetch_tep.py --convert     # convert only, from the raw folder
    python scripts/fetch_tep.py --raw-dir D:/faultlab-data/raw   # keep the 1.4 GB elsewhere

Source: Rieth, Amsel, Tran and Cook (2017), "Additional Tennessee Eastman Process
Simulation Data for Anomaly Detection Evaluation", Harvard Dataverse,
doi:10.7910/DVN/6C3JR1.

The raw .RData files (~1.4 GB) go in data/raw/ (gitignored), or wherever
--raw-dir or the FAULTLAB_RAW environment variable points. The slice
written to data/tep/ is small enough to commit, so the repository still runs
offline after a fresh clone:

    data/tep/normal/train_<run>.parquet         50 fault-free training runs
    data/tep/idv<k>/train_<run>.parquet         20 faulty training runs per IDV 1-20
    data/tep/idv<k>/test_<run>.parquet          10 faulty testing runs per IDV 1-20
    data/tep/manifest.csv                       one row per file, with its fault onset

Each frame is indexed by hours since the run started, (sample - 1) * 3 / 60, and
holds the 52 columns xmeas_1..xmeas_41, xmv_1..xmv_11 as float32. The fault
starts at 1 h in training runs and 8 h in testing runs (Rieth et al.); the
manifest records it per file so nothing downstream has to remember that.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("FAULTLAB_RAW", ROOT / "data" / "raw"))
OUT = ROOT / "data" / "tep"

DOI = "doi:10.7910/DVN/6C3JR1"
API = "https://dataverse.harvard.edu/api"
WANTED = ["TEP_FaultFree_Training.RData", "TEP_Faulty_Training.RData", "TEP_Faulty_Testing.RData"]
USER_AGENT = "faultlab-fetch/1.0"

N_NORMAL = 50
N_TRAIN = 20
N_TEST = 10
FAULTS = range(1, 21)
ONSET = {"train": 1.0, "test": 8.0}       # hours, from the dataset description
SAMPLE_HOURS = 3.0 / 60.0

COLUMNS = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]


def _get(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60)


def file_list() -> list[dict]:
    with _get(f"{API}/datasets/:persistentId/?persistentId={DOI}") as r:
        meta = json.loads(r.read().decode("utf-8"))
    return [
        {"id": f["dataFile"]["id"], "name": f["dataFile"]["filename"], "bytes": f["dataFile"]["filesize"]}
        for f in meta["data"]["latestVersion"]["files"]
    ]


def download(files: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f["name"] not in WANTED:
            continue
        dest = RAW / f["name"]
        if dest.exists() and dest.stat().st_size == f["bytes"]:
            print(f"  have {f['name']}")
            continue
        part = dest.with_suffix(".part")
        print(f"  downloading {f['name']} ({f['bytes'] / 1e6:.0f} MB) ...", flush=True)
        with _get(f"{API}/access/datafile/{f['id']}") as r, open(part, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
        if part.stat().st_size != f["bytes"]:
            raise RuntimeError(f"{f['name']}: got {part.stat().st_size} bytes, expected {f['bytes']}")
        part.replace(dest)


def _load(name: str):
    import pyreadr

    print(f"  reading {name} ...", flush=True)
    frame = next(iter(pyreadr.read_r(str(RAW / name)).values()))
    frame.columns = [c.strip() for c in frame.columns]
    # Halve the footprint straight away: the faulty-testing file alone is ~10M rows.
    for c in COLUMNS:
        frame[c] = frame[c].astype("float32")
    return frame


def _write(run, mechanism: str, split: str, run_id: int, manifest: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    run = run.sort_values("sample")
    df = run[COLUMNS].copy()
    df.index = ((run["sample"].to_numpy() - 1) * SAMPLE_HOURS).round(6)
    df.index.name = "hours_elapsed"
    onset = None if mechanism == "normal" else ONSET[split]

    path = OUT / mechanism / f"{split}_{run_id:03d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df)
    meta = dict(table.schema.metadata or {})
    meta[b"faultlab"] = json.dumps({"mechanism": mechanism, "split": split, "run": run_id,
                                    "onset_hours": onset, "source": DOI}).encode()
    pq.write_table(table.replace_schema_metadata(meta), path, compression="zstd")
    manifest.append({"mechanism": mechanism, "split": split, "run": run_id, "onset_hours": onset,
                     "rows": len(df), "hours": float(df.index[-1]),
                     "path": path.relative_to(OUT).as_posix()})


def convert() -> None:
    import pandas as pd

    manifest: list[dict] = []

    df = _load("TEP_FaultFree_Training.RData")
    for run_id in range(1, N_NORMAL + 1):
        _write(df[df["simulationRun"] == run_id], "normal", "train", run_id, manifest)
    del df
    gc.collect()

    for name, split, n in [("TEP_Faulty_Training.RData", "train", N_TRAIN),
                           ("TEP_Faulty_Testing.RData", "test", N_TEST)]:
        df = _load(name)
        df = df[(df["simulationRun"] <= n) & (df["faultNumber"].isin(list(FAULTS)))]
        gc.collect()
        for (fault, run_id), run in df.groupby(["faultNumber", "simulationRun"]):
            _write(run, f"idv{int(fault)}", split, int(run_id), manifest)
        del df
        gc.collect()

    pd.DataFrame(manifest).to_csv(OUT / "manifest.csv", index=False)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {len(manifest)} runs to {OUT} ({size / 1e6:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="show the dataset's files and stop")
    ap.add_argument("--convert", action="store_true", help="skip the download step")
    ap.add_argument("--raw-dir", default="", help="where the .RData files live (default data/raw)")
    args = ap.parse_args()
    if args.raw_dir:
        global RAW
        RAW = Path(args.raw_dir)

    if not args.convert:
        files = file_list()
        for f in files:
            mark = "*" if f["name"] in WANTED else " "
            print(f" {mark} {f['id']:>8}  {f['name']:32} {f['bytes'] / 1e6:8.1f} MB")
        if args.list:
            return 0
        download(files)
    convert()
    return 0


if __name__ == "__main__":
    sys.exit(main())
