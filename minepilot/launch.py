"""Interactive menu for Finder launches. Real play always starts a fresh board."""

import subprocess
import sys
import time

from .policy import ROOT
from .report import export


def prompt(question, choices, default):
    while True:
        key = input(question).strip() or default
        if key in choices:
            return choices[key]
        print("请输入列出的编号。")


def select_policy():
    current = ROOT / "weights/policy.npz"
    previous = sorted((ROOT / "runs").glob("session-*/latest.npz"), key=lambda f: f.stat().st_mtime)
    if previous:
        print("发现上次本机训练的权重", previous[-1].parent.name)
        print("1  使用上次训练权重    2  使用交付权重")
        return prompt("选择权重 [1]  ", {"1": previous[-1], "2": current}, "1")
    return current


def main():
    print("""
MinePilot   ·   本地扫雷训练台

1  真机自动通关        2  真机边玩边学
3  数值环境加速训练    4  数值环境评估
5  查看交付报告        0  退出
""")
    mode = prompt(
        "选择模式 [1]  ",
        {"1": "play", "2": "learn", "3": "train", "4": "eval", "5": "report", "0": ""},
        "1",
    )
    if not mode:
        return
    if mode == "report":
        path = ROOT / "reports" / "minesweeper.html"
        if not path.exists():
            path = ROOT / "runs" / "report.html"
            export(
                [
                    ROOT / "runs" / n
                    for n in (
                        "real-advanced",
                        "real-intermediate",
                        "real-beginner",
                        "live-learn",
                        "advanced",
                    )
                ],
                path,
            )
        subprocess.run(["/usr/bin/open", str(path)], check=True)
        return
    print("1  初级    2  中级    3  高级")
    level = prompt("选择难度 [1]  ", {"1": "beginner", "2": "intermediate", "3": "advanced"}, "1")
    default = {"play": 10, "learn": 30, "train": 3000, "eval": 1000}[mode]
    while True:
        raw = input(f"局数 [默认 {default}，输入 0 持续运行]  ").strip()
        if not raw or raw.isdecimal():
            break
    n = int(raw or default)
    ck = select_policy()
    real = mode in ("play", "learn")
    if real:
        from .clip import fetch, model_path

        if not model_path().is_file():
            print("正在获取固定版本的 CLIP 权重，约 605 MB。")
            fetch()
        print("即将重置现有扫雷棋盘并接管鼠标。按住 Esc 可停止，切出游戏会暂停。")
    out = ROOT / "runs" / (time.strftime("session-%Y%m%d-%H%M%S-") + mode)
    cmd = [
        sys.executable,
        "-m",
        "minepilot",
        mode,
        "--level",
        level,
        "-n",
        str(n),
        "--resume",
        str(ck),
        "--out",
        str(out),
        "--open",
        "--port",
        "0",
    ]
    if mode == "train":
        cmd.extend(["--lr", ".008"])
    try:
        result = subprocess.run(cmd, cwd=ROOT)
    except KeyboardInterrupt:
        return
    if result.returncode:
        print("运行已停止。请检查上方提示与 README。")
        raise SystemExit(result.returncode)
    if (out / "summary.json").exists():
        print("运行记录", out)
        if (out / "latest.npz").exists():
            print("可继续训练", out / "latest.npz")
        import json

        complete = json.loads((out / "summary.json").read_text())["games"]
        if complete == sum(1 for _ in (out / "episodes.jsonl").open()):
            export([out], out / "report.html")
            print("离线报告", out / "report.html")
            subprocess.run(["/usr/bin/open", str(out / "report.html")])


if __name__ == "__main__":
    main()
