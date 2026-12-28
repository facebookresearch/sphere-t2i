# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from ..encoders import EMPTY_CAPTION, image_tensor
from ..s3edit import fit, known_tokens, segment_tokens, stretch
from ..sampling import spherify

TASKS = ("edit", "depth", "layout", "inpaint", "outpaint")


def stroke(draw, rng, size):
    """One free-form brush stroke on a mask."""
    x, y = rng.uniform(0, size, 2)
    width = int(rng.integers(max(4, size // 32), max(8, size // 8)))
    points = [(x, y)]
    for _ in range(rng.integers(2, 8)):
        angle, length = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.3) * size
        x = float(np.clip(x + length * math.cos(angle), 0, size - 1))
        y = float(np.clip(y + length * math.sin(angle), 0, size - 1))
        points.append((x, y))
    draw.line(points, fill=255, width=width, joint="curve")
    r = width // 2
    for x, y in points:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=255)


def inpaint_mask(rng, size, cover):
    """[S, S] mask of the pixels to generate: boxes and brush strokes in equal parts,
    until a share of the image drawn from the range `cover` is masked."""
    target = rng.uniform(*cover)
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(64):
        if rng.random() < 0.5:
            w, h = rng.uniform(0.1, 0.5, 2) * size
            x, y = rng.uniform(0, size - w), rng.uniform(0, size - h)
            draw.rectangle([x, y, x + w, y + h], fill=255)
        else:
            stroke(draw, rng, size)
        if np.asarray(mask).mean() / 255 >= target:
            break
    mask = torch.from_numpy(np.asarray(mask) > 127)
    # A last shape can overshoot the range: the rows below its upper end stay known.
    mask[mask.float().mean(dim=1).cumsum(0) / size > cover[1]] = False
    return mask


def outpaint_mask(rng, size, band, most, window):
    """[S, S] mask of the pixels to generate: a band at each border with probability
    one half, at least one and at most `most` of each axis in total, or everything
    outside a square window at a random position. `band` and `window` are the ranges of
    their relative sizes."""
    mask = torch.zeros(size, size, dtype=torch.bool)
    if rng.random() < 0.5:
        chosen = rng.random(4) < 0.5
        if not chosen.any():
            chosen[rng.integers(4)] = True
        share = np.where(chosen, rng.uniform(*band, 4), 0.0).reshape(2, 2)
        share *= np.minimum(1.0, most / np.maximum(share.sum(1, keepdims=True), most))
        (left, right), (top, bottom) = np.rint(share * size).astype(int)
        mask[:, :left] = True
        mask[:, size - right :] = True
        mask[:top] = True
        mask[size - bottom :] = True
    else:
        side = round(rng.uniform(*window) * size)
        x, y = rng.integers(0, size - side + 1, 2)
        mask[:] = True
        mask[y : y + side, x : x + side] = False
    return mask


class EditPairs(Dataset):
    """A jsonl of {"source": path, "image": path of the edited image, "instruction":
    text}, with paths relative to the jsonl; unreadable or too small pairs are
    skipped."""

    def __init__(self, path, size):
        self.root, self.size = Path(path).parent, size
        self.records = [json.loads(line) for line in open(path)]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        for i in range(index, index + len(self)):
            record = self.records[i % len(self)]
            try:
                with (
                    Image.open(self.root / record["source"]) as source,
                    Image.open(self.root / record["image"]) as target,
                ):
                    if min(*source.size, *target.size) >= self.size:
                        target = target.convert("RGB")
                        target = target.resize(source.size, Image.BICUBIC)
                        return (
                            image_tensor(target, self.size),
                            image_tensor(source, self.size),
                            record["instruction"],
                        )
            except OSError:
                pass
        raise ValueError(f"no readable pair of at least {self.size} px in {self.root}")


class LayoutLabels(Dataset):
    """A jsonl of {"image": path, "caption": text, "segments": path of an image of
    segment ids with 0 for nothing, "classes": {id: class name}}, with paths relative
    to the jsonl; unreadable or too small images are skipped."""

    def __init__(self, path, size):
        self.root, self.size = Path(path).parent, size
        self.records = [json.loads(line) for line in open(path)]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        for i in range(index, index + len(self)):
            record = self.records[i % len(self)]
            try:
                with (
                    Image.open(self.root / record["image"]) as image,
                    Image.open(self.root / record["segments"]) as segments,
                ):
                    if min(image.size) >= self.size:
                        segments = segments.resize(image.size, Image.NEAREST)
                        segments = np.array(fit(segments, self.size))
                        return (
                            image_tensor(image, self.size),
                            record["caption"],
                            torch.from_numpy(segments).long(),
                            {int(k): name for k, name in record["classes"].items()},
                        )
            except OSError:
                pass
        raise ValueError(f"no readable image of at least {self.size} px in {self.root}")


class EditingRows(Dataset):
    """Rows for fine-tuning the editing generator. Row i draws its task with equal
    probability among an instruction edit, depth control, layout control and in- or
    outpainting. An edit comes from the edit pairs; the other tasks build their source
    on the fly from a captioned image. Every draw is a function of the seed and i.
    """

    def __init__(self, corpus, layouts, edits, encoder_size, grid, model, ranges, seed):
        self.corpus, self.layouts, self.edits = corpus, layouts, edits
        self.encoder_size, self.grid, self.seed = encoder_size, grid, seed
        self.threshold, self.prefix = model["mask_threshold"], model["task_prefix"]
        self.names = model["seg_classes"]
        self.instances = model["generator"]["layout_instances"]
        self.ranges = ranges

    def __len__(self):
        return len(self.corpus)

    def known(self, unknown):
        return known_tokens(unknown, self.encoder_size, self.grid, self.threshold)

    def layout(self, rng, image, segments, classes):
        """The source, known tokens and layout tokens of a layout row. Every segment
        is given as layout, or a random part of them, or some as their real pixels and
        most of the others as layout, with equal probability."""
        token, r = segment_tokens(segments, self.grid), self.ranges
        ids = [k for k in classes if (token == k).any()]
        slot = dict(zip(ids, rng.permutation(len(ids)) % self.instances))
        pixels, layout, kind = [], ids, rng.integers(3)
        if kind == 1:
            share = rng.uniform(*r.layout_partial)
            layout = [k for k in ids if rng.random() < share]
        if kind == 2:
            share = rng.uniform(*r.layout_pixels)
            pixels = [k for k in ids if rng.random() < share]
            rest = [k for k in ids if k not in pixels]
            layout = [k for k in rest if rng.random() < r.layout_rest]
        shown = torch.isin(segments, torch.tensor(pixels, dtype=torch.long))
        known = self.known(~shown) if pixels else torch.zeros_like(token, dtype=bool)
        cls = torch.full_like(token, -1)
        inst = cls.clone()
        for k in layout:
            here = (token == k) & ~known
            cls[here] = self.names.index(classes[k])
            inst[here] = slot[k]
        return torch.where(shown, image, 0.0), known, cls, inst

    def __getitem__(self, index):
        rng, r = np.random.default_rng([self.seed, index]), self.ranges
        task = ("edit", "depth", "layout", "mask")[rng.integers(4)]
        if task == "mask":
            task = ("inpaint", "outpaint")[rng.integers(2)]
        none = torch.full((self.grid**2,), -1)
        row = dict(
            known=torch.ones(self.grid**2, dtype=torch.bool),
            layout_class=none,
            layout_instance=none,
            task=TASKS.index(task),
        )
        if task == "edit":
            image, source, text = self.edits[rng.integers(len(self.edits))]
            return dict(
                row, image=image, source=source, text=text, caption=EMPTY_CAPTION
            )
        if task == "layout":
            image, caption, segments, classes = self.layouts[
                rng.integers(len(self.layouts))
            ]
            source, known, cls, inst = self.layout(rng, image, segments, classes)
            row.update(known=known, layout_class=cls, layout_instance=inst)
        else:
            image, caption = self.corpus[index]
            # The source of a depth row is filled in the training step.
            source = torch.zeros_like(image)
        if task in ("inpaint", "outpaint"):
            size = image.shape[-1]
            unknown = (
                inpaint_mask(rng, size, r.inpaint_cover)
                if task == "inpaint"
                else outpaint_mask(
                    rng, size, r.outpaint_band, r.outpaint_most, r.outpaint_window
                )
            )
            source, row["known"] = torch.where(unknown, 0.0, image), self.known(unknown)
        text = f"{self.prefix[task]} {caption}"
        return dict(row, image=image, source=source, text=text, caption=caption)


def determined(z, source, known, task, degrees):
    """[B, N] in [0, 1]: how far the source fixes each token of the target `z`. Given
    pixels fix their tokens. In an edit, a token within the first of the two `degrees`
    of its source token is fixed, fading linearly to free at the second. A depth map
    fixes none."""
    near, far = degrees
    cosine = F.cosine_similarity(z, source, dim=-1).clamp(-1, 1)
    angle = torch.rad2deg(torch.acos(cosine))
    edit = 1.0 - ((angle - near) / (far - near)).clamp(0, 1)
    fixed = torch.where(task[:, None] == TASKS.index("edit"), edit, known.float())
    return torch.where(task[:, None] == TASKS.index("depth"), 0.0, fixed)


def editing_inputs(rows, z, encoder, depth_head, degrees):
    """The generator's source inputs for a batch of `EditingRows`, and the share [B, N]
    of each target token that the source leaves free. The source of a depth row is the
    depth of its own target, read from the latent `z`."""
    device = z.device
    sources, known, task = (rows[k].to(device) for k in ("source", "known", "task"))
    depth = task == TASKS.index("depth")
    if depth.any():
        maps = stretch(depth_head(z[depth]))
        sources[depth] = F.interpolate(maps, size=sources.shape[-2:], mode="bilinear")
    latents = spherify(encoder(sources)) * known[..., None]
    layout = (rows["layout_class"].to(device), rows["layout_instance"].to(device))
    free = 1.0 - determined(z, latents, known, task, degrees)
    return dict(source=latents, known=known, layout=layout), free
