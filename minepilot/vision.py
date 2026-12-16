"""Pixel observations only. CLIP with a text-initialized residual ridge head."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from .clip import ClipEncoder

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "vision.npz"
LEVELS = {"beginner": (9, 9, 10), "intermediate": (16, 16, 40), "advanced": (16, 30, 99)}
DESCRIPTIONS = [
    "a red triangular flag on a black pole",
    "a covered gray square button",
    "an empty gray square",
    "a blue number 1",
    "a green number 2",
    "a red number 3",
    "a dark blue number 4",
    "a dark red number 5",
    "a teal number 6",
    "a black number 7",
    "a gray number 8",
]
PROMPTS = [f"a screenshot of {s} on gray in Minesweeper" for s in DESCRIPTIONS]


class ReadError(ValueError):
    pass


@dataclass(frozen=True)
class Grid:
    x: int
    y: int
    level: str

    @property
    def shape(self):
        return LEVELS[self.level][:2]

    @property
    def mines(self):
        return LEVELS[self.level][2]

    def point(self, r, c):
        if not (0 <= r < self.shape[0] and 0 <= c < self.shape[1]):
            raise ValueError("cell outside board")
        return self.x + 14 + 28 * c, self.y + 14 + 28 * r

    @property
    def restart(self):
        return self.x + 14 * self.shape[1], self.y - 41

    def crop(self, img):
        h, w = self.shape
        return img[self.y : self.y + h * 28, self.x : self.x + w * 28, :3]


def locate(img):
    """Use the long white top rim, header counters and cell grid for registration."""
    white = img[:, :, 0] > 245
    ys = np.flatnonzero(white.sum(1) >= 260)
    for y in ys[:32].tolist():
        row = img[y, :, :3].min(1) >= 245
        starts, ends = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2).T
        for start, end in zip(starts.tolist(), ends.tolist()):
            for level, (h, w, _) in LEVELS.items():
                if abs(end - start - 21 - w * 28) > 1:
                    continue
                g = Grid(start + 12, y + 71, level)
                gr = g.crop(img)
                if gr.shape[:2] != (h * 28, w * 28):
                    continue
                if not (gr[:2, 4::28, 0] < 160).all():
                    continue
                if not (gr[-1, 4::28, 0] > 231).all():
                    continue
                x, cy = g.restart
                if img[cy - 11 : cy + 11, x - 11 : x + 11, 0].max() < 235:
                    continue
                return g
    raise ReadError("未找到 28 点网格，请展开 Minesweeper 窗口、关闭弹窗并保持默认主题。")


def focused(tile, label=None):
    # Keep the bevel for featureless cells. Suppress neighboring borders on glyphs.
    return Image.fromarray(tile if label in (-1, 0) else tile[4:24, 4:24])


def fit(device="mps"):
    data = np.load(ROOT / "assets/observations.npz")
    labels, pixels = data["labels"], data["pixels"]
    encoder = ClipEncoder(device)
    texts = encoder.text(PROMPTS)
    images = [focused(p, l) for p, l in zip(pixels, labels)]
    samples = [ImageEnhance.Brightness(im).enhance(k) for k in (1.0, 0.92, 1.08) for im in images]
    features = encoder.encode(samples)
    target = np.eye(len(texts), dtype=np.float32)[np.tile(labels + 2, 3)]
    prior = texts.T * 2.0
    # Solve only the small dual system. Backbone parameters remain frozen.
    delta = features.T @ np.linalg.solve(
        features @ features.T + 0.017 * np.eye(len(features)), target - features @ prior
    )
    head = (prior + delta).astype("f")
    logits = features @ head
    if not np.array_equal(logits.argmax(1), target.argmax(1)):
        raise ReadError("CLIP 适配器训练检查未通过")
    # Neighborhood language similarities in the RL observation lookup.
    embeddings = texts.copy()
    embeddings[labels + 2] = features[: len(labels)]
    semantics = embeddings @ texts.T
    semantics = (semantics - semantics[1:8].mean(0)) / np.maximum(semantics[1:8].std(0), 0.01)
    WEIGHTS.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        WEIGHTS,
        head=head,
        texts=texts,
        labels=labels,
        embeddings=embeddings,
        semantics=semantics.clip(-3, 3),
        prompts=PROMPTS,
    )
    print(
        f"CLIP {encoder.device} | {len(images)} 个真实格子 · {len(samples)} 个训练样本 | 拟合检查 {len(samples)}/{len(samples)}"
    )


class Reader:
    """Memoize only exact matches to previously encoded on-screen pixels."""

    def __init__(self, device="mps"):
        model = np.load(WEIGHTS)
        self.head = model["head"]
        self.emb = model["embeddings"]
        self.encoder = ClipEncoder(device)
        self.cache = {}
        self.encoded = 0

    def predict(self, unique):
        features = self.encoder.encode([Image.fromarray(u) for u in unique.values()])
        self.encoded += len(features)
        scores = features @ self.head
        for (key, t), feat, s in zip(unique.items(), features, scores):
            l = int(s.argmax()) - 2
            if l not in (-1, 0) and s[l + 2] > 0.54 and feat @ self.emb[l + 2] > 0.91:
                self.cache[key] = l
                continue
            # Rare glyphs not represented by the few-shot examples. Conservative
            # native palette checks, never infer a hidden cell from a low score.
            ink = t.reshape(-1, 3).astype(int)
            r, g, b = ink[ink.sum(1).argmin()]
            if g > r + 40 and b > r + 40 and abs(g - b) < 40:
                l = 6
            elif max(r, g, b) < 40 and np.sum(ink[:, 0] > ink[:, 1] + 40) < 3:
                l = 7
            elif max(r, g, b) - min(r, g, b) < 6 and 55 < r < 165:
                l = 8
            else:
                raise ReadError(f"无法可靠识别格子 RGB={r, g, b}，暂停操作")
            self.cache[key] = l

    def read(self, grid):
        h, w = grid.shape[0] // 28, grid.shape[1] // 28
        tiles = grid.reshape(h, 28, w, 28, 3).transpose(0, 2, 1, 3, 4)
        self.hit = None
        if np.any(tiles[:, :, 4, 4, 0] > 225):
            red = (tiles[:, :, 4, 4, 0] > 225) & (tiles[:, :, 4, 4, 1] < 125)
            if red.any():
                # Only the visible red explosion, not other end-screen mines.
                if red.sum() != 1:
                    raise ReadError("爆炸区域不明确")
                self.hit = tuple(map(int, np.argwhere(red)[0]))
                return None
        bg = tiles[:, :, 4, 4, 0]
        if np.any((bg < 168) | (bg > 207)):
            raise ReadError("画面被遮挡或亮度异常")
        # Raised tiles have white top/left and dark bottom/right. Outer rim
        # clips individual sides, so use the visible sides only.
        covered = tiles[:, :, 7, 27, 0] < 155
        covered[:, -1] = tiles[:, -1, 27, 7, 0] < 155
        covered[-1, -1] = tiles[-1, -1, 0, 7, 0] > 225
        board = np.where(covered, -1, 0).astype(np.int8)
        # Glyph bounding box. Exact byte keys have no hash collision ambiguity.
        centers = tiles[:, :, 4:24, 4:24]
        ink = (tiles[:, :, 8:20, 9:19, 0].min((2, 3)) < 166) | (
            tiles[:, :, 8:20, 9:19, 1].min((2, 3)) < 166
        )
        unique = {}
        coords = []
        for r, c in zip(*np.nonzero(ink)):
            t = centers[r, c]
            key = t.tobytes()
            if key not in self.cache:
                unique[key] = t
            coords.append((r, c, key))
        if unique:
            self.predict(unique)
        for r, c, k in coords:
            board[r, c] = self.cache[k]
        return board


if __name__ == "__main__":
    fit()
