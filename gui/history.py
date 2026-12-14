"""All-or-nothing market snapshots shared by content, selected per portfolio."""
import hashlib
import os
from pathlib import Path
import re
import tempfile
import threading

import data

_download_lock = threading.Lock()


def folder_for(root, key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Invalid market snapshot.")
    return Path(root) / "markets" / key


def acquire(root, cutoff):
    exclusive = data.yahoo_history_end(cutoff)
    directory = Path(root) / "markets"
    directory.mkdir(parents=True, exist_ok=True)
    with _download_lock, tempfile.TemporaryDirectory(dir=directory) as temp:
        stage = Path(temp) / "prices"
        saved, failed = data.download_all(start_date=data.START_DATE, end_date=exclusive,
                                          data_folder=stage, sleep_sec=0.25)
        names = [*data.STOCKS, *data.BENCHMARK]
        if failed or set(saved) != set(names):
            raise ValueError("Incomplete Yahoo Finance download. Your simulation is unchanged.")
        digest = hashlib.sha256(cutoff.encode())
        for name in names:
            frame = data.load_stock(name, stage)
            if len(frame) < 50 or data.latest_data_date(frame) > cutoff:
                raise ValueError("Choose a later end date with at least 50 valid trading sessions.")
            digest.update((stage / f"{name}.csv").read_bytes())
        stocks = data.load_all(stage)
        bench = data.load_benchmark(stage)
        dates = bench.index
        for frame in stocks.values():
            dates = dates.intersection(frame.index)
        if len(dates) < 50:
            raise ValueError("Fewer than 50 common market sessions. Choose a later date.")
        key = digest.hexdigest()
        target = folder_for(root, key)
        if not target.exists():
            os.replace(stage, target)
        return key, stocks, bench
