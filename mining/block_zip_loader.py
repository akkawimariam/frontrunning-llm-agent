"""Load block JSON from disk and/or a zip archive (no full unzip required)."""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import json
import os
import re
import zipfile
from collections import OrderedDict
from typing import Dict, Optional

BLOCK_RE = re.compile(r"block_(\d+)\.json$", re.IGNORECASE)


class BlockStore:
    """
    Read block_{N}.json from a flat disk directory and/or paths inside a zip.
    Disk is checked first; zip is the fallback.
    """

    def __init__(
        self,
        disk_dir: Optional[str] = None,
        zip_path: Optional[str] = None,
        zip_prefix: str = "",
        cache_size: int = 128,
    ):
        self.disk_dir = disk_dir
        self.zip_path = zip_path
        prefix = (zip_prefix or "").strip("/\\")
        self.zip_prefix = f"{prefix}/" if prefix else ""
        self._cache_size = cache_size
        self._cache: OrderedDict[int, Optional[Dict]] = OrderedDict()
        self._zip_index: Dict[int, str] = {}
        self._zip: Optional[zipfile.ZipFile] = None

        if zip_path and os.path.isfile(zip_path):
            self._build_zip_index()

    def _build_zip_index(self) -> None:
        assert self.zip_path
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            for name in zf.namelist():
                norm = name.replace("\\", "/")
                if not norm.endswith(".json"):
                    continue
                if self.zip_prefix and not norm.startswith(self.zip_prefix):
                    continue
                m = BLOCK_RE.search(norm)
                if m:
                    self._zip_index[int(m.group(1))] = name

    @property
    def zip_block_count(self) -> int:
        return len(self._zip_index)

    def load(self, block_number: int) -> Optional[Dict]:
        if block_number in self._cache:
            self._cache.move_to_end(block_number)
            return self._cache[block_number]

        data = self._load_uncached(block_number)
        self._cache[block_number] = data
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return data

    def _load_uncached(self, block_number: int) -> Optional[Dict]:
        if self.disk_dir:
            path = os.path.join(self.disk_dir, f"block_{block_number}.json")
            if os.path.isfile(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    return None

        zip_name = self._zip_index.get(block_number)
        if not zip_name or not self.zip_path:
            return None

        try:
            if self._zip is None:
                self._zip = zipfile.ZipFile(self.zip_path, "r")
            raw = self._zip.read(zip_name)
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return None

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None
