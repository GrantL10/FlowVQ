# utils.py
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from utils.utils import calculate_metrics

def compute_eval_metrics(
    *,
    pesq_flow: Any,
    stoi_flow: Any,
    pesq_x: Any,
    stoi_x: Any,
    pesq_x_05: Any,
    stoi_x_05: Any,
    score_raw: Any,
    score_flow: Any,
    score_x: Any,
    score_x_05: Any,
    mel_flow: Any,
    mel_x: Any,
    mel_x_05: Any,
    stft_flow: Any,
    stft_x: Any,
    stft_x_05: Any,
    rtf: float,
    sample_rate: int,
) -> Dict[str, float]:
    """
    Compute per-sample metrics.
    Returns a dict with keys aligned to the CSV columns.
    """
    utmos_clean = score_raw
    utmos_flow  = score_flow
    utmos_x     = score_x
    utmos_x05   = score_x_05

    results = {
        "utmos_clean": utmos_clean,
        "utmos_flow": utmos_flow,
        "utmos_x": utmos_x,
        "utmos_x05": utmos_x05,
        "pesq_flow": pesq_flow,
        "stoi_flow": stoi_flow,
        "pesq_x": pesq_x,
        "stoi_x": stoi_x,
        "pesq_x05": pesq_x_05,
        "stoi_x05": stoi_x_05,
        "mel_flow": mel_flow,
        "mel_x": mel_x,
        "mel_x05": mel_x_05,
        "stft_flow": stft_flow,
        "stft_x": stft_x,
        "stft_x05": stft_x_05,
        "d_utmos_flow": utmos_flow - utmos_clean,
        "d_utmos_x": utmos_x - utmos_clean,
        "d_utmos_x05": utmos_x05 - utmos_clean,
        "rtf": rtf,
    }
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v 
            for k, v in results.items()}


@dataclass
class MetricsCSVLogger:
    """
    Per-sample metric logger:
      - append rows incrementally into a CSV
      - write summary CSV at the end
    """
    out_dir: Path
    ckpt: str = ""
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S"))
    filename_prefix: str = "val_results"
    save_every: int = 20
    encoding: str = "utf-8-sig"  # Excel friendly (especially for non-ASCII)
    _rows: list = field(default_factory=list, init=False)
    _header_written: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / f"{self.filename_prefix}_{self.run_id}.csv"
        self.summary_path = self.out_dir / f"val_summary_{self.run_id}.csv"

        # Fixed column order (easy to align/concat across runs)
        self.columns = [
            "run_id", "ckpt", "noisy_name", "clean_name",
            "rtf",
            "utmos_clean", "utmos_flow", "utmos_x", "utmos_x05",
            "pesq_flow", "stoi_flow",
            "pesq_x", "stoi_x",
            "pesq_x05", "stoi_x05",
            "mel_flow", "mel_x", "mel_x05",
            "stft_flow", "stft_x", "stft_x05",
            "d_utmos_flow", "d_utmos_x", "d_utmos_x05",
        ]

    def add(
        self,
        *,
        noisy_name: str,
        clean_name: str,
        metrics: Dict[str, float],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        row = {
            "run_id": self.run_id,
            "ckpt": self.ckpt,
            "noisy_name": str(noisy_name),
            "clean_name": str(clean_name),
        }
        row.update(metrics or {})
        if extra:
            # Extra fields can also be written to the CSV (ignored if not in columns)
            row.update(extra)

        full_row = {k: row.get(k, np.nan) for k in self.columns}
        self._rows.append(full_row)

        if len(self._rows) >= self.save_every:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return

        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        with open(self.csv_path, "a", newline="", encoding=self.encoding) as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            if not file_exists:
                writer.writeheader()
            writer.writerows(self._rows)

        self._rows.clear()

    def finalize(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Flush remaining rows; generate summary CSV.
        Returns (df_all, df_summary).
        """
        self.flush()

        df = pd.read_csv(self.csv_path)

        metric_cols = [
            "rtf",
            "utmos_clean", "utmos_flow", "utmos_x", "utmos_x05",
            "pesq_flow", "stoi_flow", "pesq_x", "stoi_x", "pesq_x05", "stoi_x05",
            "mel_flow", "mel_x", "mel_x05",
            "stft_flow", "stft_x", "stft_x05",
            "d_utmos_flow", "d_utmos_x", "d_utmos_x05",
        ]

        # Common summaries: count/mean/std/min/median/max + quantiles
        summary = df[metric_cols].agg(["count", "mean", "std", "min", "median", "max"])
        q = df[metric_cols].quantile([0.25, 0.75]).rename(index={0.25: "q25", 0.75: "q75"})
        summary = pd.concat([summary, q], axis=0)
        summary = summary.round(4)

        summary.to_csv(self.summary_path, encoding=self.encoding, float_format="%.4f")
        return df, summary


@dataclass
class MetricsCSVLogger_raw:
    """
    Per-sample metric logger:
      - append rows incrementally into a CSV
      - write summary CSV at the end
    """
    out_dir: Path
    ckpt: str = ""
    run_id: str = field(default_factory=lambda: time.strftime("%Y%m%d_%H%M%S"))
    filename_prefix: str = "val_results"
    save_every: int = 20
    encoding: str = "utf-8-sig"  # Excel friendly (especially for non-ASCII)
    _rows: list = field(default_factory=list, init=False)
    _header_written: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / f"{self.filename_prefix}_{self.run_id}.csv"
        self.summary_path = self.out_dir / f"val_summary_{self.run_id}.csv"

        # Fixed column order (easy to align/concat across runs)
        self.columns = [
            "run_id", "ckpt", "clean_name",
            "rtf",
            "utmos_clean", "utmos_flow", "utmos_x", "utmos_x05",
            "pesq_flow", "stoi_flow",
            "pesq_x", "stoi_x",
            "pesq_x05", "stoi_x05",
            "mel_flow", "mel_x", "mel_x05",
            "stft_flow", "stft_x", "stft_x05",
            "d_utmos_flow", "d_utmos_x", "d_utmos_x05",
        ]

    def add(
        self,
        *,
        clean_name: str,
        metrics: Dict[str, float],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        row = {
            "run_id": self.run_id,
            "ckpt": self.ckpt,
            "clean_name": str(clean_name),
        }
        row.update(metrics or {})
        if extra:
            row.update(extra)

        full_row = {k: row.get(k, np.nan) for k in self.columns}
        self._rows.append(full_row)

        if len(self._rows) >= self.save_every:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return

        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        with open(self.csv_path, "a", newline="", encoding=self.encoding) as f:
            writer = csv.DictWriter(f, fieldnames=self.columns)
            if not file_exists:
                writer.writeheader()
            writer.writerows(self._rows)

        self._rows.clear()

    def finalize(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Flush remaining rows; generate summary CSV.
        Returns (df_all, df_summary).
        """
        self.flush()

        df = pd.read_csv(self.csv_path)

        metric_cols = [
            "rtf",
            "utmos_clean", "utmos_flow", "utmos_x", "utmos_x05",
            "pesq_flow", "stoi_flow", "pesq_x", "stoi_x", "pesq_x05", "stoi_x05",
            "mel_flow", "mel_x", "mel_x05",
            "stft_flow", "stft_x", "stft_x05",
            "d_utmos_flow", "d_utmos_x", "d_utmos_x05",
        ]

        # Common summaries: count/mean/std/min/median/max + quantiles
        summary = df[metric_cols].agg(["count", "mean", "std", "min", "median", "max"])
        q = df[metric_cols].quantile([0.25, 0.75]).rename(index={0.25: "q25", 0.75: "q75"})
        summary = pd.concat([summary, q], axis=0)
        summary = summary.round(4)

        summary.to_csv(self.summary_path, encoding=self.encoding, float_format="%.4f")
        return df, summary










