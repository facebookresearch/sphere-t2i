# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .editing import bbox, components, dilate
from .sampling import gaussian, renoise, spherify


def spread(n_source, n_target, device):
    """For n_target ordered positions, the indices into n_source ordered tokens: a
    linear stretch or squash."""
    q = (torch.arange(n_target, device=device, dtype=torch.float32) + 0.5) / n_target
    return (q * n_source).floor().clamp(0, n_source - 1).long()


def own_tokens(tokens, source, target):
    """`target` [T, T] class ids filled with the `tokens` [T, T, C] whose class in
    `source` [T, T] is the same.

    Each run of a class along a column takes that column's tokens of the class. Where
    the column has none, rows map linearly between the top and bottom row of the class,
    and columns by rank within the row. -> (canvas, the classes left empty because the
    source has fewer than 3 tokens of them).
    """
    out = torch.zeros_like(tokens)
    missing = []
    for c in target.unique().tolist():
        t, s = target == c, source == c
        rest = t.clone()
        for x in t.any(0).nonzero().flatten().tolist():
            rows, src = t[:, x].nonzero().flatten(), s[:, x].nonzero().flatten()
            if len(src):
                out[rows, x] = tokens[
                    src[spread(len(src), len(rows), tokens.device)], x
                ]
                rest[rows, x] = False
        if not bool(rest.any()):
            continue
        if int(s.sum()) < 3:
            missing.append(c)
            continue
        src_rows, rows = s.any(1).nonzero().flatten(), rest.any(1).nonzero().flatten()
        s0, s1, t0, t1 = (
            float(src_rows.min()),
            float(src_rows.max()),
            float(rows.min()),
            float(rows.max()),
        )
        for y in rows.tolist():
            yf = s0 + (y - t0) * (s1 - s0) / (t1 - t0) if t1 > t0 else 0.5 * (s0 + s1)
            ys = int(src_rows[(src_rows.float() - yf).abs().argmin()])
            cols, src = rest[y].nonzero().flatten(), s[ys].nonzero().flatten()
            out[y, cols] = tokens[ys, src[spread(len(src), len(cols), tokens.device)]]
    return out, missing


def behind(target, num_objects, num_classes):
    """`target` [T, T] with every object token relabelled as the background class
    nearest to it."""
    out, known = target.clone(), target >= num_objects
    onehot = F.one_hot(target, num_classes).float() * known[..., None]
    for _ in range(target.shape[0]):
        if bool(known.all()):
            break
        near = F.avg_pool2d(onehot.permute(2, 0, 1)[None], 3, 1, 1)[0].permute(1, 2, 0)
        new = (near.sum(-1) > 0) & ~known
        out[new] = near[new].argmax(-1)
        onehot[new] = F.one_hot(out[new], num_classes).float()
        known = known | new
    return out


def stretch(s0, s1, t0, t1):
    """For the positions t0 .. t1 - 1, the positions in s0 .. s1 - 1 under the linear
    map of one range onto the other."""
    return [int(s0 + (t + 0.5 - t0) / (t1 - t0) * (s1 - s0)) for t in range(t0, t1)]


class Painter:
    """Zero-shot layout control with a S3Pipeline: `read` a reference image, or sample
    a `reference` of a caption, then `paint` class maps.

    `seed` seeds the noise generator directly; `angle` is the re-noising angle in
    degrees.
    """

    def __init__(self, pipe):
        self.pipe = pipe
        self.grid = pipe.config["generator"]["grid_size"]
        self.classes = pipe.config["seg_classes"]
        self.num_objects = pipe.config["seg_num_objects"]
        self.related = {
            self.classes.index(c): [self.classes.index(x) for x in group]
            for group in pipe.config["seg_related_classes"]
            for c in group
        }

    def _noise(self, seed):
        return gaussian(seed, self.pipe.num_tokens, self.pipe.latent_dim).to(
            self.pipe.device
        )

    @torch.no_grad()
    def reference(self, caption, seed=0):
        """The sample of `caption` without control: its image, latents and the class of
        each token."""
        latents = self.pipe.predict(spherify(self._noise(seed)), caption)
        image = self.pipe.decode(latents, caption)[0]
        return self._reference(caption, latents, image)

    @torch.no_grad()
    def read(self, image, caption):
        """A PIL image as the reference: its latents and the class of each token.
        `caption` describes it."""
        return self._reference(caption, self.pipe.encode([image]), image)

    def _reference(self, caption, latents, image):
        T = self.grid
        prob = self.pipe.segment(latents)
        objects = (
            F.adaptive_max_pool2d(
                (prob.argmax(1, keepdim=True) < self.num_objects).float(), (T, T)
            )[0, 0]
            > 0
        )
        return SimpleNamespace(
            caption=caption,
            latents=latents,
            objects=objects,
            labels=F.adaptive_avg_pool2d(prob, (T, T))[0].argmax(0),
            image=image,
        )

    @torch.no_grad()
    def paint(self, ref, class_map, seed=0, angle=80.0):
        """The reference laid out as `class_map`: [grid, grid] class ids. Each painted object takes the reference's object of its class, fitted to the bounding box of its painted
        region. `seed` gives the noise the painted grid is re-noised with."""
        T = self.grid
        target = torch.as_tensor(class_map, dtype=torch.long, device=self.pipe.device)
        if target.shape != (T, T):
            raise ValueError(
                f"the class map must be {T} x {T}, got {tuple(target.shape)}"
            )
        if int(target.min()) < 0 or int(target.max()) >= len(self.classes):
            raise ValueError(
                f"the class map may only hold class ids 0 to {len(self.classes) - 1}"
            )
        tokens = ref.latents[0].view(T, T, -1)
        background = behind(target, self.num_objects, len(self.classes))
        own = ref.labels.masked_fill(
            dilate(ref.objects | (ref.labels < self.num_objects), 2), -1
        )
        count = torch.bincount(own[own >= 0], minlength=len(self.classes))
        source = own.clone()
        for c in background.unique().tolist():
            others = [
                x for x in self.related.get(c, []) if x != c and int(count[x]) >= 3
            ]
            if int(count[c]) < 3 and others:
                source[own == max(others, key=lambda x: int(count[x]))] = c
        canvas, missing = own_tokens(tokens, source, background)
        if missing:
            raise ValueError(
                "the reference has too few tokens of: "
                + ", ".join(self.classes[c] for c in missing)
            )
        for c in target[target < self.num_objects].unique().tolist():
            found = [m for m in components(ref.labels == c) if int(m.sum()) >= 2]
            if not found:
                raise ValueError(f"the reference has no {self.classes[c]}")
            for k, blob in enumerate(components(target == c)):
                instance = found[k % len(found)]
                (t0, t1, l0, l1), (s0, s1, m0, m1) = bbox(blob), bbox(instance)
                ys, xs = stretch(s0, s1, t0, t1), stretch(m0, m1, l0, l1)
                take = blob[t0:t1, l0:l1] | instance[ys][:, xs]
                canvas[t0:t1, l0:l1][take] = tokens[ys][:, xs][take]
        out = self.pipe.predict(
            renoise(canvas.reshape(1, T * T, -1), self._noise(seed), angle), ref.caption
        )
        return self.pipe.decode(out, ref.caption)[0]
