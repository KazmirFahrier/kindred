"""Object-store abstraction for the data lake.

Writes partitioned parquet. The default backend is the local filesystem so the
pipeline runs with zero infra. ``root`` is a local path, so an S3/MinIO bucket has
to be mounted as a folder first; an ``s3://`` URL would need a new implementation
of this class. Keeping one ``LakeStore`` seam means only this file would change.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class LakeStore:
    """Partition-aware parquet store over a root prefix."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def _dataset_dir(self, name: str) -> Path:
        return self._root / name

    def write(self, name: str, frame: pd.DataFrame, *, partition_on: str | None = None) -> Path:
        """Write ``frame`` as parquet under ``name``, optionally partitioned.

        Writes are deterministic and idempotent: the dataset directory is
        replaced wholesale so re-running a stage can never leave stale shards, and
        shard names are fixed, so the same input gives the same files byte for byte.
        """
        target = self._dataset_dir(name)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(frame, preserve_index=False)
        if partition_on is not None:
            pq.write_to_dataset(
                table,
                root_path=str(target),
                partition_cols=[partition_on],
                basename_template="part-{i}.parquet",
            )
        else:
            pq.write_table(table, str(target / "part-0000.parquet"))
        return target

    def read(self, name: str) -> pd.DataFrame:
        target = self._dataset_dir(name)
        if not target.exists():
            raise FileNotFoundError(f"dataset '{name}' not found under {self._root}")
        result: pd.DataFrame = pq.read_table(str(target)).to_pandas()
        return result

    def glob_path(self, name: str) -> str:
        """Return a DuckDB/Spark-friendly glob for every parquet shard."""
        return str(self._dataset_dir(name) / "**" / "*.parquet")
