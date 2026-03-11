#!/usr/bin/env python3
"""Convert evaluation_report.json to Excel (evaluation_report.xlsx)."""

import json
import sys
from pathlib import Path

try:
    import openpyxl
except ImportError:
    print("Install openpyxl: pip install openpyxl", file=sys.stderr)
    sys.exit(1)


def load_report(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_excel(report: dict, out_path: Path) -> None:
    wb = openpyxl.Workbook()

    # --- Summary sheet ---
    ws_summary = wb.active
    ws_summary.title = "Summary"
    ws_summary.append(["Execution timestamp", report.get("execution_timestamp", "")])
    ws_summary.append(["Folder", report.get("folder", "")])
    ws_summary.append(["Total files", report.get("total_files", 0)])
    ws_summary.append(["Total metrics", report.get("total_metrics", 0)])

    # --- Per-file scores sheet ---
    ws_files = wb.create_sheet("Per-file scores")
    score_columns = report.get("score_columns", [])
    header = ["File", "Prompt", "URL"]
    for metric in score_columns:
        header.extend([f"{metric} (pre)", f"{metric} (post)", f"{metric} (Δ)"])
    ws_files.append(header)

    for row in report.get("per_file_scores", []):
        file_name = row.get("file", "")
        prompt = row.get("prompt", "")
        url = row.get("url", "")
        scores = row.get("scores", {})
        data_row = [file_name, prompt, url]
        for metric in score_columns:
            m = scores.get(metric, {})
            data_row.append(m.get("pre"))
            data_row.append(m.get("post"))
            data_row.append(m.get("deviation"))
        ws_files.append(data_row)

    # --- Averages sheet ---
    ws_avg = wb.create_sheet("Averages")
    ws_avg.append(["Metric", "Avg pre", "Avg post", "Avg deviation"])
    for metric, vals in report.get("averages", {}).items():
        ws_avg.append([
            metric,
            vals.get("avg_pre"),
            vals.get("avg_post"),
            vals.get("avg_deviation"),
        ])

    wb.save(out_path)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    report_path = script_dir / "evaluation_report.json"
    out_path = script_dir / "evaluation_report.xlsx"

    if not report_path.exists():
        print(f"Not found: {report_path}", file=sys.stderr)
        sys.exit(1)

    report = load_report(report_path)
    write_excel(report, out_path)
    print(f"Written: {out_path}")


if __name__ == "__main__":
    main()
