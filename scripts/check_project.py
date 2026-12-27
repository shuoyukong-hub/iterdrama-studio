#!/usr/bin/env python3
"""Single offline verification entry point. All desktop libraries are disposable."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="运行离线回归，无需模型、密钥或正式作品库")
    parser.add_argument("--desktop", action="store_true", help="增加 Windows 工作台、导出和播放测试")
    parser.add_argument("--exe", type=Path, help="另测 Windows 发布目录中的 IterDrama.exe")
    parser.add_argument("--report-dir", type=Path, help="保存各项日志、耗时与结果 JSON 的新目录")
    args = parser.parse_args()
    if args.exe and not args.exe.is_file():
        parser.error("--exe 指定的程序不存在")
    if (args.desktop or args.exe) and os.name != "nt":
        parser.error("桌面自检需要 Windows 环境")
    output = args.report_dir
    if output:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error("为保留已有记录，--report-dir 请指定空目录")
    python = [sys.executable, "-B", "-X", "utf8"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    env["PYTHONPATH"] = os.pathsep.join(
        [
            *(str(ROOT / name) for name in ("src", "scripts", "desktop")),
            *filter(None, [env.get("PYTHONPATH")]),
        ]
    )
    for key in list(env):
        if key.upper().endswith(("_API_KEY", "_KEY")) or key.upper().startswith(
            ("ITERDRAMA_", "WRITER_", "EVALUATOR_", "DEEPSEEK_", "SPEAKER_REGISTRY")
        ):
            env.pop(key)
    checks = [
        ("unit", [*python, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]),
        (
            "cli",
            [
                *python,
                "scripts/run_audio_drama.py",
                "--from-json",
                "docs/examples/voice_check.json",
                "--no-audio",
            ],
        ),
    ]
    if args.desktop:
        checks.extend(
            [
                ("workbench", [*python, "desktop/test_workbench.py"]),
                ("connections", [*python, "desktop/test_connections.py"]),
                ("recovery", [*python, "desktop/test_recovery.py"]),
                ("tutorial", [*python, "desktop/test_tutorial.py"]),
                ("desktop", [*python, "desktop/main.py", "--self-test"]),
            ]
        )
    if args.exe:
        checks.append(("executable", [str(args.exe.resolve()), "--self-test"]))

    rows = []
    for name, command in checks:
        print(f"检查 {name} …", flush=True)
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="iterdrama-check-") as scratch:
            cfg = dict(env, ITERDRAMA_HOME=scratch, ITERDRAMA_QA="1")
            row = {"name": name, "passed": False}
            try:
                proc = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=cfg,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=300,
                    encoding="utf-8",
                    errors="replace",
                )
                log = proc.stdout
                row.update(returncode=proc.returncode, passed=proc.returncode == 0)
                if name in {"unit", "connections"}:
                    count = re.search(r"Ran (\d+) tests?", log)
                    row["tests"] = int(count[1]) if count else 0
                    row["passed"] = row["passed"] and row["tests"] > 0
                if command[-1] == "--self-test":
                    qa = Path(scratch) / "IterDrama" / "checks"
                    verdict = qa / "result.txt"
                    detail = verdict.read_text(encoding="utf-8") if verdict.exists() else "缺少自检回执"
                    row["passed"] = row["passed"] and detail.strip() == "OK"
                    log += "\n" + detail
                    if row["passed"]:
                        row["playback"] = json.loads((qa / "play.json").read_text(encoding="utf-8"))
                        row["exports"] = sorted(f.suffix for f in qa.glob("case.*") if f.stat().st_size > 0)
                        row["passed"] = len(row["exports"]) == 7
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                log = str(exc)
                row["passed"] = False
            row["seconds"] = round(time.perf_counter() - start, 2)
            rows.append(row)
            print(
                "通过" if row["passed"] else "失败",
                name,
                f"{row['tests']} 项" if row.get("tests") else "",
                flush=True,
            )
            if not row["passed"]:
                print(log[-2500:], flush=True)
            if output:
                (output / f"{name}.log").write_text(log, encoding="utf-8")
                (output / "results.json").write_text(
                    json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
                )
    passed = sum(r["passed"] for r in rows)
    print(f"离线检查通过 {passed} / {len(rows)} 组")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
