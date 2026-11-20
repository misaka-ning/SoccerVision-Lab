"""Tk dashboard for the resumable K230 serial evaluation.

This monitor is read-only: it inspects ``state.json``, batch manifests,
result files, and the host process tree.  It never starts, stops, deletes, or
modifies the evaluation job.  Start the job separately with
``run_full_eval_serial.py --resume``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk


ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "full_eval_serial")
parser.add_argument("--job-pattern", default="run_full_eval_serial.py")
args = parser.parse_args()
RUN_DIR = args.run_dir.resolve()
STATE = RUN_DIR / "state.json"
JOB_PATTERN = args.job_pattern
UPLOAD_PATTERN = "upload_kmodel_segments.py"


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def process_lines(pattern: str) -> list[str]:
    try:
        result = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True, timeout=2)
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


class EvalMonitor(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("K230 量化评估监控 · " + RUN_DIR.name)
        self.geometry("1120x760")
        self.minsize(980, 640)
        self.configure(bg="#0b1220")
        self.started_at = None
        self.last_completed = 0
        self.last_time = time.time()
        self._setup_style()
        self._build()
        self.after(1000, self.refresh)

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Root.TFrame", background="#0b1220")
        style.configure("Header.TFrame", background="#111827")
        style.configure("Card.TFrame", background="#182235")
        style.configure("Title.TLabel", background="#111827", foreground="#f8fafc", font=("Sans", 19, "bold"))
        style.configure("Subtitle.TLabel", background="#111827", foreground="#93a4bd", font=("Sans", 10))
        style.configure("CardTitle.TLabel", background="#182235", foreground="#a9b9d0", font=("Sans", 10, "bold"))
        style.configure("Value.TLabel", background="#182235", foreground="#f8fafc", font=("Sans", 20, "bold"))
        style.configure("Detail.TLabel", background="#182235", foreground="#c7d2e3", font=("Sans", 10))
        style.configure("Online.TLabel", background="#182235", foreground="#4ade80", font=("Sans", 11, "bold"))
        style.configure("Offline.TLabel", background="#182235", foreground="#fb7185", font=("Sans", 11, "bold"))
        style.configure("Warn.TLabel", background="#182235", foreground="#fbbf24", font=("Sans", 10, "bold"))
        style.configure("Eval.Horizontal.TProgressbar", troughcolor="#27344a", background="#38bdf8", bordercolor="#27344a", lightcolor="#38bdf8", darkcolor="#38bdf8")

    def _build(self) -> None:
        header = ttk.Frame(self, style="Header.TFrame", padding=(26, 20, 26, 18))
        header.pack(fill="x")
        ttk.Label(header, text="K230 量化评估监控", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="YOLO11 MultiTask · " + RUN_DIR.name + " · 只读监控", style="Subtitle.TLabel").pack(anchor="w", pady=(5, 0))

        body = ttk.Frame(self, style="Root.TFrame", padding=18)
        body.pack(fill="both", expand=True)
        self.cards = {}
        card_row = ttk.Frame(body, style="Root.TFrame")
        card_row.pack(fill="x", pady=(0, 14))
        for key, title in (("status", "任务状态"), ("progress", "总体进度"), ("speed", "处理速度"), ("eta", "预计剩余")):
            frame = ttk.Frame(card_row, style="Card.TFrame", padding=16)
            frame.pack(side="left", fill="both", expand=True, padx=5)
            ttk.Label(frame, text=title, style="CardTitle.TLabel").pack(anchor="w")
            value = ttk.Label(frame, text="读取中…", style="Value.TLabel")
            value.pack(anchor="w", pady=(8, 2))
            detail = ttk.Label(frame, text="", style="Detail.TLabel")
            detail.pack(anchor="w")
            self.cards[key] = (value, detail)

        progress_card = ttk.Frame(body, style="Card.TFrame", padding=16)
        progress_card.pack(fill="x", pady=(0, 14))
        self.progress = ttk.Progressbar(progress_card, style="Eval.Horizontal.TProgressbar", maximum=100, value=0)
        self.progress.pack(fill="x")
        self.progress_text = ttk.Label(progress_card, text="", style="Detail.TLabel")
        self.progress_text.pack(anchor="w", pady=(8, 0))

        split = ttk.PanedWindow(body, orient="horizontal")
        split.pack(fill="both", expand=True)
        left = ttk.Frame(split, style="Card.TFrame", padding=16)
        right = ttk.Frame(split, style="Card.TFrame", padding=16)
        split.add(left, weight=3); split.add(right, weight=2)
        ttk.Label(left, text="当前批次 / 进程", style="CardTitle.TLabel").pack(anchor="w")
        self.batch_text = tk.Text(left, height=12, wrap="word", bg="#111827", fg="#dbeafe", insertbackground="#dbeafe", relief="flat", font=("DejaVu Sans Mono", 10), padx=10, pady=10)
        self.batch_text.pack(fill="both", expand=True, pady=(10, 0))
        self.batch_text.configure(state="disabled")
        ttk.Label(right, text="最近完成批次", style="CardTitle.TLabel").pack(anchor="w")
        self.recent = tk.Text(right, height=12, wrap="word", bg="#111827", fg="#c7d2e3", relief="flat", font=("DejaVu Sans Mono", 10), padx=10, pady=10)
        self.recent.pack(fill="both", expand=True, pady=(10, 0))
        self.recent.configure(state="disabled")

        footer = ttk.Frame(body, style="Root.TFrame", padding=(4, 12, 4, 0))
        footer.pack(fill="x")
        self.updated = ttk.Label(footer, text="", style="Subtitle.TLabel")
        self.updated.pack(side="left")
        ttk.Button(footer, text="立即刷新", command=self.refresh).pack(side="right")

    def _set_text(self, widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _job_state(self, state: dict) -> tuple[str, list[str], list[str]]:
        jobs = [line for line in process_lines(JOB_PATTERN) if line.split()[0] != str(os.getpid())]
        uploads = process_lines(UPLOAD_PATTERN)
        if jobs:
            return "运行中", jobs, uploads
        if state.get("completed") and len(state["completed"]) >= state.get("total", 0):
            return "已完成", jobs, uploads
        if STATE.exists():
            return "未运行 / 可恢复", jobs, uploads
        return "等待启动", jobs, uploads

    def refresh(self) -> None:
        state = read_json(STATE)
        total = int(state.get("total", 0) or 0)
        completed = len(state.get("completed", []) or [])
        percent = 100.0 * completed / total if total else 0.0
        status, jobs, uploads = self._job_state(state)
        now = time.time()
        if self.started_at != (state.get("run_started_at") or state.get("started_at")):
            self.started_at = state.get("run_started_at") or state.get("started_at") or now
        baseline = int(state.get("run_started_completed", 0) or 0)
        elapsed = max(0.0, now - self.started_at)
        delta_completed = max(0, completed - baseline)
        rate = delta_completed / elapsed if elapsed > 1 and delta_completed else 0.0
        remaining = (total - completed) / rate if rate > 0 else None
        batch_size = int(state.get("batch_size", 16) or 16)
        batch_id = state.get("last_batch")
        active_batch = state.get("active_batch")
        if active_batch is None:
            active_batch = (completed // batch_size) if total and completed < total else None
        batch_completed = state.get("batch_completed", 0)
        phase = state.get("phase", "")
        current_file = state.get("current_file", "")

        self.cards["status"][0].configure(text=status, style="Online.TLabel" if status in ("运行中", "已完成") else "Warn.TLabel")
        self.cards["status"][1].configure(text=(phase or ("串口上传中" if uploads else ("K230 批处理/结果下载" if jobs else ""))))
        self.cards["progress"][0].configure(text=f"{completed}/{total}")
        self.cards["progress"][1].configure(text=f"{percent:.1f}% · 批大小 {batch_size}")
        if total and completed >= total:
            self.cards["speed"][0].configure(text="已完成")
            self.cards["speed"][1].configure(text=f"共 {total} 张")
            self.cards["eta"][0].configure(text="00:00")
            self.cards["eta"][1].configure(text="评估任务已结束")
        else:
            self.cards["speed"][0].configure(text=f"{rate * 60:.1f} 张/分" if rate else "重新采样中…")
            self.cards["speed"][1].configure(text=f"{rate:.3f} 张/秒" if rate else "完成新批次后显示")
            self.cards["eta"][0].configure(text=self._format_duration(remaining) if remaining is not None else "—")
            self.cards["eta"][1].configure(text=f"本次运行 {self._format_duration(elapsed)}")
        self.progress.configure(value=percent)
        self.progress_text.configure(text=f"已完成 {completed} 张，剩余 {max(0, total - completed)} 张")

        current_lines = [f"状态: {status}", f"总图片: {total}", f"已完成: {completed}", f"批大小: {batch_size}", f"当前批次: {active_batch if active_batch is not None else '—'}", f"批内进度: {batch_completed}/{state.get('batch_total', batch_size)}", f"阶段: {phase or '—'}", f"当前文件: {current_file or '—'}", f"最近提交批次: {batch_id if batch_id is not None else '—'}", "", f"主进程: {'是' if jobs else '否'}"]
        pc_state = read_json(RUN_DIR / "pc_state.json")
        if pc_state:
            current_lines += [f"PC FP32: {pc_state.get('completed', 0)}/{pc_state.get('total', 0)}"]
        if state.get("error"):
            current_lines += ["错误: " + state["error"]]
        if "batch_uploaded" in state:
            current_lines += [f"本批上传: {state['batch_uploaded']}/{state.get('batch_total', 16)}"]
        current_lines += jobs[:2]
        if uploads:
            current_lines += ["", "上传子进程:"] + uploads[:2]
        self._set_text(self.batch_text, "\n".join(current_lines))

        recent = []
        for path in sorted(RUN_DIR.glob("batch_*"))[-5:]:
            if path.is_dir():
                result_count = len(list(path.glob("*.json")))
                mask_count = len(list(path.glob("*.mask")))
                recent.append(f"{path.name}: {result_count} json / {mask_count} mask")
        self._set_text(self.recent, "\n".join(recent) if recent else "尚无已完成批次")
        self.updated.configure(text=f"最后刷新: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.after(1000, self.refresh)

    @staticmethod
    def _format_duration(seconds: float | None) -> str:
        if seconds is None:
            return "—"
        seconds = max(0, int(seconds))
        days, rem = divmod(seconds, 86400); hours, rem = divmod(rem, 3600); minutes, secs = divmod(rem, 60)
        if days: return f"{days}天 {hours:02d}:{minutes:02d}"
        if hours: return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"


if __name__ == "__main__":
    EvalMonitor().mainloop()
