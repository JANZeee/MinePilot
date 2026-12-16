"""macOS window capture and mouse events. No access to app internals."""

import subprocess
import time

import numpy as np
import Quartz as Q
from AppKit import NSWorkspace
from PIL import Image

from .vision import LEVELS, ROOT, Reader, ReadError, locate

APP = "Offline Games"
TITLE = "Minesweeper"


def windows():
    return Q.CGWindowListCopyWindowInfo(Q.kCGWindowListOptionOnScreenOnly, 0)


def game_window():
    return next(
        (
            w
            for w in windows()
            if w.get("kCGWindowOwnerName") == APP
            and w.get("kCGWindowName") in (TITLE, APP)
            and w["kCGWindowBounds"]["Height"] > 350
        ),
        None,
    )


def capture(n):
    cg = Q.CGWindowListCreateImage(
        Q.CGRectNull,
        Q.kCGWindowListOptionIncludingWindow,
        n,
        Q.kCGWindowImageBoundsIgnoreFraming | Q.kCGWindowImageNominalResolution,
    )
    if cg is None:
        raise RuntimeError("窗口不可见或无录屏权限")
    w, h = Q.CGImageGetWidth(cg), Q.CGImageGetHeight(cg)
    buf = Q.CGDataProviderCopyData(Q.CGImageGetDataProvider(cg))
    return np.asarray(
        Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", Q.CGImageGetBytesPerRow(cg), 1)
    )


def catalog_label(image):
    """Find the two lines 'Minesweeper / Classic Puzzle' by their rasterized text."""
    mask = np.load(ROOT / "assets/label.npz")["mask"]
    h, w = mask.shape
    gray = image[:, :, 1]
    match = []
    for ink in (gray > 90, gray < 145):
        # A short series of foreground/background probes, then full-mask comparison.
        m, n = gray.shape[0] - h + 1, gray.shape[1] - w + 1
        if min(m, n) < 1:
            return None
        possible = np.ones((m, n), bool)
        for mark in (True, False):
            pixels = np.argwhere(mask == mark)
            for i, j in pixels[np.linspace(0, len(pixels) - 1, 16, dtype=int)]:
                possible &= ink[i : i + m, j : j + n] == mark
        for y, x in np.argwhere(possible)[:100]:
            if y > 60 and (mask != ink[y : y + h, x : x + w]).mean() < 0.035:
                match.append((int(x + w // 2), int(y + h // 2)))
    return match[0] if len(match) == 1 else None


def escape():
    if Q.CGEventSourceKeyState(Q.kCGEventSourceStateCombinedSessionState, 53):
        raise KeyboardInterrupt


class Desktop:
    def __init__(self, level, device, delay, monitor):
        if not Q.CGPreflightScreenCaptureAccess() or not Q.CGPreflightPostEventAccess():
            raise PermissionError("请在系统设置中为启动程序启用屏幕录制和辅助功能权限。")
        self.reader = Reader(device)
        self.delay = delay
        self.monitor = monitor
        self.frame = None
        self.board = None
        subprocess.run(["/usr/bin/open", "-a", APP], check=True)
        for _ in range(30):
            time.sleep(0.1)
            window = game_window()
            if (
                window is not None
                and NSWorkspace.sharedWorkspace().frontmostApplication().localizedName() == APP
            ):
                break
        else:
            raise RuntimeError("请打开 Offline Games 中的 Minesweeper 并显示棋盘。")
        self.pid = window["kCGWindowOwnerPID"]
        self.n = window["kCGWindowNumber"]
        self.bounds = dict(window["kCGWindowBounds"])
        self.title = window.get("kCGWindowName")
        if self.title == APP:
            for _ in range(8):
                point = catalog_label(capture(self.n))
                if point:
                    self.click(point)
                    break
                time.sleep(0.15)
            else:
                raise RuntimeError("在游戏列表中未识别出 Minesweeper，请打开该游戏再启动。")
            for _ in range(20):
                time.sleep(0.1)
                window = game_window()
                if (
                    window is not None
                    and window.get("kCGWindowName") == TITLE
                    and window["kCGWindowNumber"] == self.n
                ):
                    self.title = TITLE
                    time.sleep(0.35)
                    break
            else:
                raise RuntimeError("未出现扫雷棋盘")
        img = capture(self.n)
        self.grid = locate(img)
        if self.grid.level != level:
            self.select(level, img)
        self.board = None

    def guard(self, xy, modal=False):
        escape()
        m = self.monitor

        def active():
            return NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier() == self.pid

        if not active():
            if not (m.latest and m.server):
                raise RuntimeError("游戏失去焦点，停止鼠标操作。")
            # Switching to the local dashboard must never send it a game click.
            m.pause.touch(exist_ok=True)
            print("已暂停鼠标操作。在本地监控页点击继续可返回游戏。", flush=True)
        if m.pause.exists() and self.board is not None:
            time.sleep(0.1)
            paused, _ = self.observe()
        else:
            paused = None
        if m.check():
            # Only a deliberate resume from the local page restores focus.
            subprocess.run(["/usr/bin/open", "-a", APP], check=True)
            time.sleep(0.45)
            if self.board is not None:
                now, _ = self.observe()
                if now is None or not np.array_equal(now, paused if paused is not None else self.board):
                    raise RuntimeError("暂停时棋盘有变化，已停止。请以最近检查点重新启动。")
        if not active():
            raise RuntimeError("游戏未在前台")
        b = self.bounds
        x, y = xy
        if not (0 < x < b["Width"] and 55 < y < b["Height"]):
            raise RuntimeError("点击越界")
        pos = (b["X"] + x, b["Y"] + y)
        for w in windows():
            v = w["kCGWindowBounds"]
            if (
                w.get("kCGWindowOwnerName") == "Dock"
                and w.get("kCGWindowLayer") == 20
                and v["Height"] > 800
            ):
                continue
            if (
                v["X"] <= pos[0] < v["X"] + v["Width"]
                and v["Y"] <= pos[1] < v["Y"] + v["Height"]
                and w.get("kCGWindowAlpha", 1) > 0.1
                and w.get("kCGWindowLayer", 0) >= 0
            ):
                if modal:
                    if (
                        w.get("kCGWindowOwnerPID") == self.pid
                        and w["kCGWindowNumber"] == modal[0]
                        and dict(v) == modal[1]
                    ):
                        break
                    raise RuntimeError("难度窗口已移动或消失")
                if (
                    w["kCGWindowNumber"] != self.n
                    or dict(v) != b
                    or w.get("kCGWindowName") != self.title
                ):
                    raise RuntimeError("目标窗口移动或被遮挡，停止鼠标操作。")
                break
        else:
            raise RuntimeError("游戏窗口已关闭")
        return pos

    def click(self, xy, right=False, modal=False):
        pos = self.guard(xy, modal)

        def send(kind):
            event = Q.CGEventCreateMouseEvent(None, kind, pos, int(right))
            Q.CGEventPost(Q.kCGHIDEventTap, event)

        send(Q.kCGEventMouseMoved)
        time.sleep(self.delay)
        try:
            send(Q.kCGEventRightMouseDown if right else Q.kCGEventLeftMouseDown)
            time.sleep(self.delay)
        finally:
            send(Q.kCGEventRightMouseUp if right else Q.kCGEventLeftMouseUp)
        time.sleep(self.delay)

    def select(self, level, img):
        h, w = img.shape[:2]
        region = img[h - 120 : h - 35, w // 2 - 155 : w // 2]
        mask = (region[:, :, 0] > 150) & (region[:, :, 1] < 125) & (region[:, :, 2] > 190)
        y, x = np.nonzero(mask)
        if len(x) < 500:
            raise RuntimeError("未找到紫色难度按钮")
        self.click((int(x.mean()) + w // 2 - 155, int(y.mean()) + h - 120))
        time.sleep(0.38)
        popup = next(
            (
                a
                for a in windows()
                if a.get("kCGWindowOwnerPID") == self.pid
                and (a["kCGWindowBounds"]["Width"], a["kCGWindowBounds"]["Height"]) == (340, 260)
            ),
            None,
        )
        if popup is None:
            raise RuntimeError("未出现难度菜单")
        b = popup["kCGWindowBounds"]
        index = list(LEVELS).index(level)
        self.click(
            (b["X"] - self.bounds["X"] + 70, b["Y"] - self.bounds["Y"] + 74 + 48 * index),
            modal=(popup["kCGWindowNumber"], dict(b)),
        )
        time.sleep(0.46)
        self.grid = locate(capture(self.n))
        if self.grid.level != level:
            raise RuntimeError("难度切换未生效")

    def observe(self):
        image = capture(self.n)
        g = self.grid
        if image.shape[:2] != (int(self.bounds["Height"]), int(self.bounds["Width"])):
            raise ReadError("窗口已缩放")
        if image[g.y - 70, g.x + 6, :3].min() < 231:
            reg = locate(image)
            if reg.level != g.level or abs(reg.y - g.y) > 20 or reg.x != g.x:
                raise ReadError("棋盘布局变化，已停止")
            self.grid = g = reg
        self.frame = g.crop(image).copy()
        board = self.reader.read(self.frame)
        if board is None:
            return None, "loss"
        return board, "win" if np.count_nonzero(board >= 0) == board.size - g.mines else None

    def reset(self):
        self.board = None
        self.click(self.grid.restart)
        time.sleep(0.045)
        for _ in range(12):
            board, outcome = self.observe()
            if outcome is None and np.all(board == -1):
                self.board = board
                return board.copy()
            time.sleep(0.03)
        raise RuntimeError("笑脸重置后未出现全新棋盘")

    def apply(self, actions):
        for kind, r, c in actions:
            self.click(self.grid.point(r, c), kind == "flag")
        time.sleep(0.026)
        deadline = time.monotonic() + 1.3
        while True:
            try:
                board, status = self.observe()
            except ReadError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.045)
                continue
            if status == "loss":
                board = self.board.copy()
                board[self.reader.hit] = -3
                return board, status
            if ((self.board >= 0) & (board != self.board)).any():
                raise ReadError("已翻开的数字变化，停止操作")
            if ((self.board == -2) & (board != -2)).any():
                raise ReadError("原旗帜消失，停止操作")
            if status == "win":
                if (board == -2).sum() != self.grid.mines:
                    raise ReadError("未确认通关旗帜")
                return board, status
            if all(
                (board[r, c] == -2 if k == "flag" else board[r, c] >= 0) for k, r, c in actions
            ) and not np.array_equal(self.board, board):
                # Chords can be delayed by one display frame. If a chord did not
                # fully resolve, wait for another observation, then replan.
                if (
                    any(
                        (board[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2] == -1).any()
                        for k, r, c in actions
                        if k == "chord"
                    )
                    and time.monotonic() < deadline - 1.16
                ):
                    time.sleep(0.015)
                    continue
                self.board = board
                return board.copy(), None
            if time.monotonic() > deadline:
                raise ReadError(f"超时未确认动作 {actions}")
            time.sleep(0.021)
