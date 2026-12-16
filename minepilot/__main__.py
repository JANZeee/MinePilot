"""MinePilot CLI. Run from the project root with python -m minepilot --help."""

import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .dashboard import serve
from .policy import ROOT, Actor, reward_for
from .sim import LEVELS, Simulator


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


class Monitor:
    def __init__(self, path, port):
        self.path = path
        path.mkdir(exist_ok=True, parents=True)
        self.pause = path / "PAUSE"
        self.stop = path / "STOP"
        for name in (self.pause, self.stop):
            name.unlink(missing_ok=True)
        self.t = 0
        self.latest = {}
        self.server = None
        self.on_stop = None
        if port >= 0:
            self.server = serve(path, port)
            print(f"监控 http://127.0.0.1:{self.server.server_port}/", flush=True)

    def check(self):
        paused = self.pause.exists()
        while self.pause.exists() and not self.stop.exists():
            time.sleep(0.15)
        if self.stop.exists():
            raise KeyboardInterrupt
        return paused

    def show(self, game, state, always=False):
        if not always and time.monotonic() - self.t < 0.1:
            return
        self.t = time.monotonic()
        frame = getattr(game, "frame", None)
        if frame is not None:
            from PIL import Image

            tmp = self.path / "frame.tmp"
            Image.fromarray(frame).save(tmp, "JPEG", quality=92, subsampling=0)
            tmp.replace(self.path / "frame.jpg")
        self.latest = dict(state, image=frame is not None)
        atomic_json(self.path / "latest.json", self.latest)

    def finish(self, status):
        if self.latest:
            self.latest["status"] = status
            atomic_json(self.path / "latest.json", self.latest)
        if self.server:
            self.server.shutdown()
            self.server.server_close()


def run(args, mon):
    real = args.mode in ("play", "learn")
    learning = args.mode in ("train", "learn")
    actor = Actor.load(args.resume) if args.resume else Actor(args.seed)
    if not learning:
        actor.rng = np.random.default_rng(args.seed)
    if args.open and mon.server:
        subprocess.run(["/usr/bin/open", f"http://127.0.0.1:{mon.server.server_port}/"], check=True)
        time.sleep(0.9)
    if real:
        from .desktop import Desktop

        game = Desktop(args.level, args.device, args.delay, mon)
    wins = clicks = steps = guesses = 0
    total_time = win_time = reward_sum = 0.0
    latencies = []
    n = 0
    start_updates = actor.updates
    weights0 = actor.weights.copy()
    path = mon.path
    start = time.perf_counter()
    print(f"{args.mode} · {args.level} · 起始更新 {actor.updates}", flush=True)
    while n < args.episodes or args.episodes == 0:
        if not real:
            mon.check()
        seed = args.seed + (actor.episodes if learning else n)
        if not real:
            game = Simulator(args.level, seed)
        board = game.reset()
        mines = LEVELS[args.level][2]
        traj = []
        score = 0.0
        clicked = uncertain = 0
        then = time.perf_counter()
        for step in range(1, board.size * 2 + 1):
            if not real:
                mon.check()
            tic = time.perf_counter()
            d = actor.decide(board, mines, learning, args.batch, args.conservative)
            latency = (time.perf_counter() - tic) * 1000
            latencies.append(latency)
            if len(latencies) > 100000:
                del latencies[:50000]
            nxt, outcome = game.apply(d.actions)
            reward = reward_for(board, nxt, outcome, d.actions, mines)
            score += reward
            traj.append((d, reward))
            uncertain += int(d.phase == 2)
            clicked += len(d.actions)
            elapsed = time.perf_counter() - then
            state = dict(
                mode=args.mode,
                level=args.level,
                status="running",
                episode=n + 1,
                step=step,
                reward=score,
                action=d.action,
                reason=d.reason,
                row=d.focus[0],
                col=d.focus[1],
                risk=d.risk,
                latency_ms=latency,
                board=nxt.tolist(),
                mines=mines,
                updates=actor.updates,
                elapsed=elapsed,
            )
            if real and args.trace:
                with (path / "actions.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                episode=n + 1,
                                step=step,
                                actions=d.actions,
                                risk=d.risk,
                                phase=d.phase,
                                exact=d.exact,
                                latency_ms=latency,
                                reward=reward,
                                elapsed=elapsed,
                                outcome=outcome,
                                board=nxt.tolist(),
                            )
                        )
                        + "\n"
                    )
            if outcome is not None:
                break
            mon.show(game, state)
            if np.array_equal(board, nxt):
                raise RuntimeError("动作未改变棋盘，已停止")
            board = nxt
        else:
            raise RuntimeError("单局步数超过安全上限")
        win = outcome == "win"
        total_time += elapsed
        n += 1
        wins += int(win)
        win_time += elapsed * win
        guesses += uncertain
        clicks += clicked
        steps += step
        reward_sum += score
        loss = actor.update(traj, args.lr) if learning else None
        row = dict(
            episode=n,
            mode=args.mode,
            level=args.level,
            win=win,
            seconds=elapsed,
            reward=score,
            steps=step,
            clicks=clicked,
            guesses=uncertain,
            updates=actor.updates,
            seed=None if real else seed,
            loss=loss,
        )
        with (path / "episodes.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        final = n == args.episodes
        state.update(updates=actor.updates, reason=("胜利" if win else "触雷") + " · " + d.reason)
        mon.show(game, state, real or final)
        if learning and (real or n == 1 or final or n % args.save_every == 0):
            actor.save(path / "latest.npz")
            if n % args.save_every == 0:
                actor.save(path / f"checkpoint-{actor.episodes:06d}.npz")
        # Retain the RNG state just after this update so a partially collected
        # trajectory cannot change the next rollout when training resumes.
        rng_state = actor.rng.bit_generator.state

        def summarize():
            summary = dict(
                mode=args.mode,
                level=args.level,
                games=n,
                wins=wins,
                rate=wins / n,
                avg_win_s=win_time / wins if wins else None,
                avg_s=total_time / n,
                avg_steps=steps / n,
                avg_clicks=clicks / n,
                avg_guesses=guesses / n,
                avg_reward=reward_sum / n,
                policy_ms_p50=float(np.median(latencies)),
                policy_ms_p95=float(np.percentile(latencies, 95)),
                start_updates=start_updates,
                updates=actor.updates,
                weight_delta_l2=float(np.linalg.norm(actor.weights - weights0)),
                runtime_s=time.perf_counter() - start,
                seed=args.seed,
                batch=args.batch,
                lr=args.lr if learning else None,
                conservative=args.conservative,
                delay=args.delay if real else None,
                checkpoint=(
                    str(args.resume.relative_to(ROOT))
                    if args.resume.is_relative_to(ROOT)
                    else str(args.resume)
                )
                if args.resume
                else None,
            )
            atomic_json(path / "summary.json", summary)

        def on_stop():
            if learning:
                actor.rng.bit_generator.state = rng_state
                actor.save(path / "latest.npz")
            summarize()

        mon.on_stop = on_stop
        if real or n == 1 or n % 100 == 0 or final:
            summarize()
            print(
                f"{wins}/{n} ({wins / n:.1%}) · 平均胜局 {win_time / max(1, wins):.3f}s · 奖励 {reward_sum / n:.3f} · 更新 {actor.updates}",
                flush=True,
            )
    return actor


def main():
    p = argparse.ArgumentParser(description="MinePilot · train/eval 数值环境，learn/play 真实窗口")
    p.add_argument("mode", choices=["train", "eval", "play", "learn"])
    p.add_argument("--level", choices=list(LEVELS))
    p.add_argument("-n", "--episodes", type=int, default=1, help="0 持续运行至停止")
    p.add_argument("--seed", type=int, help="训练默认 71，模拟评估默认 922000")
    p.add_argument("--baseline", action="store_true", help="仅用于 eval，启用相同求解器和未训练策略")
    p.add_argument("--open", action="store_true", help="自动打开本地监控页")
    p.add_argument("--resume", type=Path, help="恢复策略、Adam、随机数与累计更新次数")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--port", type=int, default=8765, help="-1 禁用实时网页，0 自动选择端口")
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--batch", type=int, help="一次截图最多执行的操作数")
    p.add_argument("--delay", type=float, help="每个鼠标事件间隔，秒")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument(
        "--conservative", action=argparse.BooleanOptionalAction, help="猜测时仅在最低风险集合中排序"
    )
    p.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    # A checkpoint next to a summary can inherit the original rollout settings.
    # Explicit CLI arguments always take precedence, including curriculum changes.
    if args.resume and args.mode in ("train", "learn"):
        info = args.resume.parent / "summary.json"
        if info.exists():
            saved = json.loads(info.read_text())
            if saved.get("mode") == args.mode:
                for key in ("level", "seed", "lr", "batch", "delay", "conservative"):
                    if getattr(args, key) is None and saved.get(key) is not None:
                        setattr(args, key, saved[key])
    if args.level is None:
        args.level = "beginner"
    if args.batch is None:
        args.batch = 12
    if args.delay is None:
        args.delay = 0.0015
    if args.conservative is None:
        args.conservative = False
    if args.lr is None:
        args.lr = 0.004 if args.mode == "learn" else 0.035
    if args.episodes < 0 or args.batch < 1 or args.delay < 0.001 or args.save_every < 1 or args.lr <= 0:
        p.error("参数超出范围")
    if args.baseline and (args.resume or args.mode != "eval"):
        p.error("仅独立 eval 可使用 --baseline")
    if args.mode in ("play", "learn", "eval") and not args.resume and not args.baseline:
        args.resume = ROOT / "weights/policy.npz"
    if args.seed is None:
        args.seed = 922000 if args.mode == "eval" else 71
    if args.out is None:
        args.out = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S-" + args.mode)
    if (args.out / "episodes.jsonl").exists():
        p.error("该目录已有历史记录，请使用新 --out 目录，续训用 --resume")
    if args.mode in ("play", "learn"):
        # Prevent two MinePilot processes from interleaving physical clicks.
        lock = (ROOT / "minepilot/desktop.py").open("r")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("已有真机任务在运行")
    monitor = Monitor(args.out, args.port)
    status = "stopped"
    print("日志目录", args.out, flush=True)
    try:
        run(args, monitor)
        status = "done"
    except KeyboardInterrupt:
        if monitor.on_stop:
            monitor.on_stop()
        print("已停止，保留最近完整检查点。")
    finally:
        monitor.finish(status)


if __name__ == "__main__":
    main()
