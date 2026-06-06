"""
src/logger.py — MER Training Logger
=====================================
Ghi metrics ra:
  1. CSV   : logs/metrics.csv         — dễ mở Excel / pandas
  2. JSONL : logs/metrics.jsonl       — mỗi dòng 1 epoch (dễ parse)
  3. TXT   : logs/train.log           — human-readable, đọc tail -f

Cách dùng trong train.py:
    from src.logger import TrainingLogger

    logger = TrainingLogger(log_dir="logs", phase=1, run_name="phase1_run1")

    for epoch in range(num_epochs):
        train_metrics = {"train_loss": 0.45, "lr": 1e-4}
        val_metrics   = {"val_loss": 0.38, "struct_f1": 0.96, "token1_acc": 0.94}

        logger.log_epoch(epoch, train_metrics, val_metrics)
        logger.print_epoch(epoch, train_metrics, val_metrics)  # in ra console
        logger.save_best(epoch, monitor="val_loss", mode="min", metrics=val_metrics)

    logger.close()

Files được tạo tự động nếu chưa tồn tại. Append-safe nếu resume training.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


# ===========================================================================
# TrainingLogger
# ===========================================================================

class TrainingLogger:
    """
    Logger tổng hợp cho MER training.

    Parameters
    ----------
    log_dir   : thư mục lưu log files (tự tạo nếu chưa có)
    phase     : 1, 2, hoặc 3
    run_name  : tên run, dùng làm prefix file (e.g. "phase1_run1")
    """

    def __init__(
        self,
        log_dir: str = "logs",
        phase: int = 1,
        run_name: Optional[str] = None,
    ) -> None:
        self.phase    = phase
        self.log_dir  = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Tạo run_name mặc định nếu không có
        if run_name is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"phase{phase}_{ts}"
        self.run_name = run_name

        # Paths
        self.csv_path   = self.log_dir / f"{run_name}_metrics.csv"
        self.jsonl_path = self.log_dir / f"{run_name}_metrics.jsonl"
        self.txt_path   = self.log_dir / f"{run_name}_train.log"
        self.best_path  = self.log_dir / f"{run_name}_best.json"

        # State
        self._csv_writer:   Optional[csv.DictWriter] = None
        self._csv_file:     Optional[Any]            = None
        self._csv_headers:  Optional[list]           = None
        self._best_value:   Optional[float]          = None
        self._best_epoch:   int                      = -1
        self._start_time:   float                    = time.time()

        # Setup Python logger (ghi ra file txt + console)
        self._setup_python_logger()

        self.logger.info(f"TrainingLogger initialized | run={run_name} | phase={phase}")
        self.logger.info(f"  CSV   → {self.csv_path}")
        self.logger.info(f"  JSONL → {self.jsonl_path}")
        self.logger.info(f"  LOG   → {self.txt_path}")

    # -----------------------------------------------------------------------
    # Setup
    # -----------------------------------------------------------------------

    def _setup_python_logger(self) -> None:
        """Tạo Python logger ghi ra file + stdout."""
        logger = logging.getLogger(f"mer.{self.run_name}")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False

        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # File handler
        fh = logging.FileHandler(self.txt_path, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        # Console handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        self.logger = logger

    def _init_csv(self, fieldnames: list) -> None:
        """Khởi tạo CSV writer. Gọi lần đầu khi có metrics."""
        self._csv_headers = fieldnames
        file_exists = self.csv_path.exists()
        self._csv_file   = open(self.csv_path, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            self._csv_writer.writeheader()
            self._csv_file.flush()

    # -----------------------------------------------------------------------
    # Main API
    # -----------------------------------------------------------------------

    def log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Ghi toàn bộ metrics của 1 epoch vào CSV và JSONL.

        Parameters
        ----------
        epoch         : số epoch (0-indexed)
        train_metrics : dict từ training loop  (e.g. {"train_loss": 0.45, "lr": 1e-4})
        val_metrics   : dict từ eval loop      (e.g. {"val_loss": 0.38, "struct_f1": 0.96})
        extra         : thông tin thêm tuỳ chọn (e.g. {"scheduled_sampling": False})
        """
        elapsed = time.time() - self._start_time

        row: Dict[str, Any] = {
            "epoch":    epoch,
            "phase":    self.phase,
            "run_name": self.run_name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "elapsed_s": round(elapsed, 1),
        }
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}":   v for k, v in val_metrics.items()})
        if extra:
            row.update(extra)

        # --- CSV ---
        if self._csv_writer is None:
            self._init_csv(list(row.keys()))
        else:
            # Thêm cột mới nếu cần (resume với metrics mới)
            new_keys = [k for k in row.keys() if k not in self._csv_headers]
            if new_keys:
                self._csv_headers.extend(new_keys)
                # Rewrite header không đơn giản với csv, ta dùng JSONL làm source of truth
                # CSV chỉ append, bỏ qua cột mới (ghi cảnh báo)
                self.logger.warning(f"New metric keys detected (CSV may miss): {new_keys}")

        self._csv_writer.writerow(row)
        self._csv_file.flush()

        # --- JSONL ---
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def print_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
        phase_report: Optional[Dict] = None,
    ) -> None:
        sep = "─" * 70
    
        lines = [
            sep,
            f"  Epoch {epoch:>3d}  |  Phase {self.phase}  |  {self.run_name}",
            sep,
        ]
    
        # Train metrics
        train_str = "  [TRAIN]  " + "  ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in train_metrics.items()
        )
        lines.append(train_str)
    
        # phase_report format: {metric: (value, threshold, ok)}
        # Build lookup: metric_name → ok (bool)
        report_ok: Dict[str, bool] = {}
        if phase_report:
            for metric, info in phase_report.items():
                if isinstance(info, tuple) and len(info) == 3:
                    report_ok[metric] = info[2]  # (value, threshold, ok)
    
        def fmt_val(display_key: str, metric_key: str, v: float) -> str:
            """display_key: hiện trong log, metric_key: lookup trong report_ok."""
            if metric_key in report_ok:
                suffix = " ✓" if report_ok[metric_key] else " ✗"
            else:
                suffix = ""
            return f"{display_key}={v:.4f}{suffix}"
    
        # Val loss
        loss_val = val_metrics.get("val_loss")
        if loss_val is not None:
            lines.append("  [VAL]    " + fmt_val("val_loss", "val_loss", loss_val))
    
        # Phase 1 encoder metrics
        enc_items = []
        for k in ["token1_acc", "token2_acc"]:
            if k in val_metrics:
                enc_items.append(fmt_val(k, k, val_metrics[k]))
        if enc_items:
            lines.append("  [ENC]    " + "  ".join(enc_items))
    
        # TF accuracy (Phase 2+)
        if "tf_token_acc" in val_metrics:
            lines.append("  [TF]     " + fmt_val("tf_token_acc", "tf_token_acc", val_metrics["tf_token_acc"]))
    
        # Greedy metrics (Phase 2+)
        greedy_keys = ["eos_rate", "repeat_rate", "bleu4", "exact_match"]
        greedy_items = []
        for k in greedy_keys:
            if k in val_metrics:
                greedy_items.append(fmt_val(k, k, val_metrics[k]))
        if greedy_items:
            lines.append("  [GREEDY] " + "  ".join(greedy_items) + "  ← REAL metrics")
    
        # Other metrics (struct_F1, per-flag F1, retrieval_r1, etc.)
        shown = {"val_loss", "token1_acc", "token2_acc",
                 "tf_token_acc", *greedy_keys}
        other_items = []
        for k, v in val_metrics.items():
            if k not in shown and isinstance(v, float):
                other_items.append(fmt_val(k, k, v))
        if other_items:
            lines.append("  [OTHER]  " + "  ".join(other_items))
    
        # Phase targets summary
        if phase_report:
            all_pass = all(info[2] for info in phase_report.values()
                           if isinstance(info, tuple))
            status = "✓ ALL PASS — ready to advance!" if all_pass else "✗ Not yet"
            # Per-metric detail
            detail = []
            for metric, info in phase_report.items():
                if isinstance(info, tuple):
                    val, thr, ok = info
                    sym  = "✓" if ok else "✗"
                    mode = "≥" if thr >= 0 else "≤"
                    # Xác định mode đúng từ PHASE_TARGETS
                    from src.metrics import PHASE_TARGETS
                    mode_str = "≥"
                    targets  = PHASE_TARGETS.get(self.phase, {})
                    if metric in targets:
                        mode_str = "≥" if targets[metric][1] == "ge" else "≤"
                    val_str = f"{val:.4f}" if val is not None else "N/A"
                    detail.append(f"{metric}={val_str}{mode_str}{thr} {sym}")
            lines.append(f"  [TARGET] Phase {self.phase}: {status}")
            if detail:
                lines.append(f"           " + "  ".join(detail))
    
        lines.append(sep)
    
        msg = "\n".join(lines)
        self.logger.info(msg)

    def save_best(
        self,
        epoch: int,
        monitor: str,
        metrics: Dict[str, float],
        mode: str = "min",         # "min" hoặc "max"
    ) -> bool:
        """
        Kiểm tra và cập nhật best metric. Ghi best.json nếu cải thiện.
        Trả về True nếu đây là best epoch mới.
        """
        if monitor not in metrics:
            return False

        val = metrics[monitor]
        is_best = False

        if self._best_value is None:
            is_best = True
        elif mode == "min" and val < self._best_value:
            is_best = True
        elif mode == "max" and val > self._best_value:
            is_best = True

        if is_best:
            self._best_value = val
            self._best_epoch = epoch
            best_record = {
                "epoch":   epoch,
                "monitor": monitor,
                "value":   val,
                "mode":    mode,
                "metrics": metrics,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
            }
            with open(self.best_path, "w", encoding="utf-8") as f:
                json.dump(best_record, f, indent=2, ensure_ascii=False)
            self.logger.info(
                f"  ★ New best  epoch={epoch}  {monitor}={val:.4f}  "
                f"(prev={self._best_value:.4f}  epoch={self._best_epoch})"
                if self._best_epoch != epoch else
                f"  ★ New best  epoch={epoch}  {monitor}={val:.4f}"
            )

        return is_best

    def log_message(self, msg: str, level: str = "info") -> None:
        """Ghi thông báo tuỳ ý (không phải epoch row)."""
        getattr(self.logger, level)(msg)

    def close(self) -> None:
        """Đóng file handles."""
        if self._csv_file:
            self._csv_file.close()
        self.logger.info(f"Logger closed. Best epoch={self._best_epoch}  value={self._best_value}")
        for h in self.logger.handlers[:]:
            h.close()
            self.logger.removeHandler(h)


# ===========================================================================
# Convenience: load lại metrics từ JSONL để phân tích / resume
# ===========================================================================

def load_metrics_jsonl(path: str) -> list:
    """
    Đọc toàn bộ JSONL log → list of dicts.
    Dùng để vẽ chart hoặc resume training.

        records = load_metrics_jsonl("logs/phase1_run1_metrics.jsonl")
        import pandas as pd
        df = pd.DataFrame(records)
        print(df[["epoch", "val_struct_f1", "val_token1_acc"]])
    """
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ===========================================================================
# Self-test (python -m src.logger)
# ===========================================================================

if __name__ == "__main__":
    import tempfile
    from src.metrics import PHASE_TARGETS

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = TrainingLogger(log_dir=tmpdir, phase=1, run_name="test_run")

        for epoch in range(3):
            train_m = {"loss": 0.5 - epoch * 0.1, "lr": 5e-4}
            val_m   = {
                "val_loss":   0.45 - epoch * 0.05,
                "struct_F1":  0.85 + epoch * 0.05,
                "token1_acc": 0.70 + epoch * 0.05,
                "token2_acc": 0.60 + epoch * 0.05,
                "retrieval_r1": 0.55 + epoch * 0.05,
                "f1_frac": 0.90, "f1_sqrt": 0.88,
            }
            # Simulate check_phase_targets format thật
            # {metric: (value, threshold, ok)}
            phase_report = {
                "struct_F1":  (val_m["struct_F1"],  0.92, val_m["struct_F1"]  >= 0.92),
                "token1_acc": (val_m["token1_acc"], 0.75, val_m["token1_acc"] >= 0.75),
                "token2_acc": (val_m["token2_acc"], 0.65, val_m["token2_acc"] >= 0.65),
                "val_loss":   (val_m["val_loss"],   0.35, val_m["val_loss"]   <= 0.35),
            }
            logger.log_epoch(epoch, train_m, val_m)
            logger.print_epoch(epoch, train_m, val_m, phase_report=phase_report)
            logger.save_best(epoch, monitor="val_loss", mode="min", metrics=val_m)

        logger.close()

        records = load_metrics_jsonl(str(Path(tmpdir) / "test_run_metrics.jsonl"))
        print(f"\nLoaded {len(records)} records from JSONL")
        for r in records:
            print(f"  epoch={r['epoch']}  val_loss={r['val_val_loss']:.4f}  struct_F1={r['val_struct_F1']:.4f}")

    print("\n=== Logger self-test passed ===")
