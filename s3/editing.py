# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .encoders import image_tensor
from .sampling import gaussian, renoise, spherify


def dilate(m, r=1):
    return (
        m.clone()
        if r <= 0
        else F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0
    )


def erode(m, r=1):
    return ~dilate(~m, r)


def ring(m, r=1):
    return dilate(m, r) & ~m


def bbox(m):
    rows, cols = m.any(1).nonzero().flatten(), m.any(0).nonzero().flatten()
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def components(m):
    """8-connected components of a mask, largest first."""
    h, w = m.shape
    lab = (
        torch.arange(1, h * w + 1, device=m.device, dtype=torch.float32).view(h, w) * m
    )
    for _ in range(h * w):
        new = F.max_pool2d(lab[None, None], 3, 1, 1)[0, 0] * m
        if torch.equal(new, lab):
            break
        lab = new
    return sorted([lab == i for i in lab[m].unique()], key=lambda c: -int(c.sum()))


def fill_holes(m):
    out = m.clone()
    for c in components(~m):
        r0, r1, c0, c1 = bbox(c)
        if r0 > 0 and c0 > 0 and r1 < m.shape[0] and c1 < m.shape[1]:
            out |= c
    return out


def shift_cols(m, dx):
    """[T, T, ...] moved by dx columns; zeros enter."""
    T = m.shape[1]
    out = torch.zeros_like(m)
    if dx == 0:
        return m.clone()
    if abs(dx) >= T:
        return out
    if dx > 0:
        out[:, dx:] = m[:, : T - dx]
    else:
        out[:, : T + dx] = m[:, -dx:]
    return out


def contact(m, rows=2):
    """The rows just below a mask's bounding box, one column wider on each side: its
    shadow and ground contact."""
    out = torch.zeros_like(m)
    if rows <= 0 or not bool(m.any()):
        return out
    r0, r1, c0, c1 = bbox(m)
    out[r1 : min(m.shape[0], r1 + rows), max(0, c0 - 1) : min(m.shape[1], c1 + 1)] = (
        True
    )
    return out & ~m


def mirror_below(m):
    """A mask mirrored about its bottom edge: where its reflection on water sits."""
    out = torch.zeros_like(m)
    if not bool(m.any()):
        return out
    r0, r1, _, _ = bbox(m)
    for r in range(r0, r1):
        rr = 2 * r1 - 1 - r
        if 0 <= rr < m.shape[0]:
            out[rr] |= m[r]
    return out & ~m


def support_class(lab, core, num_objects, rows=2):
    """The background class just below the subject, or None."""
    band = contact(core, rows)
    if not bool(band.any()):
        return None
    v = lab[band]
    v = v[v >= num_objects]
    return int(v.mode().values) if v.numel() else None


def auto_shift(core, lab, others, support, margin=2):
    """The largest sideways shift that stays in the frame, clear of other objects and on
    the same ground (0 = none)."""
    T = core.shape[0]
    _, r1, c0, c1 = bbox(core)
    best = None
    for dx in range(-T + 1, T):
        if dx == 0 or c0 + dx < margin or c1 + dx > T - margin:
            continue
        moved = shift_cols(core, dx)
        if bool((dilate(moved, 1) & others).any()):
            continue
        if support is not None and r1 < T:
            band = contact(moved, 2) & ~others
            if bool(band.any()) and float((lab[band] == support).float().mean()) < 0.5:
                continue
        key = (abs(dx) >= c1 - c0, abs(dx))
        if best is None or key > best[0]:
            best = (key, dx)
    return best[1] if best else 0


def fill_nearest(grid, known):
    """Unknown tokens become the propagated average of their known neighbours."""
    grid, k = grid.clone(), known.clone()
    for _ in range(max(grid.shape[:2])):
        if bool(k.all()):
            break
        num = F.avg_pool2d((grid * k[..., None]).permute(2, 0, 1)[None], 3, 1, 1)[
            0
        ].permute(1, 2, 0)
        den = F.avg_pool2d(k.float()[None, None], 3, 1, 1)[0, 0]
        new = (den > 0) & ~k
        grid[new] = num[new] / den[new][:, None]
        k = k | new
    return grid


def mirror_fill(grid, hole, source_ok):
    """Each hole token copies the token mirrored across the nearer end of its run of
    hole tokens in the same row, if that token passes `source_ok`; else the mirror
    across the other end; else the propagated average.
    """
    T = grid.shape[0]
    out = fill_nearest(grid * (~hole)[..., None], ~hole)
    hole_c, ok = hole.cpu(), ((~hole) & source_ok).cpu()
    for r in range(T):
        cols = hole_c[r].nonzero().flatten().tolist()
        if not cols:
            continue
        runs, start, prev = [], cols[0], cols[0]
        for c in cols[1:]:
            if c != prev + 1:
                runs.append((start, prev + 1))
                start = c
            prev = c
        runs.append((start, prev + 1))
        for a, b in runs:
            for j in range(a, b):
                left, right = a - 1 - (j - a), b + (b - 1 - j)
                for s in (left, right) if (j - a) <= (b - 1 - j) else (right, left):
                    if 0 <= s < T and bool(ok[r, s]):
                        out[r, j] = grid[r, s]
                        break
    return out


def push_pull_fill(image, hole):
    """A blurry fill of the pixels under hole [1, 1, S, S]: the base that a rescaled
    subject is pasted on."""
    k = 1.0 - hole
    est = (
        (image * k).sum((2, 3), keepdim=True)
        / k.sum((2, 3), keepdim=True).clamp_min(1.0)
    ).expand_as(image)
    for s in (64, 32, 16, 8, 4):
        num, den = F.avg_pool2d(image * k, s), F.avg_pool2d(k, s)
        level = F.interpolate(
            num / den.clamp_min(1e-6),
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        ok = (
            F.interpolate(
                (den > 0.05).float(),
                size=image.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            > 0.99
        )
        est = torch.where(ok, level, est)
    return image * k + est * hole


def composite(base, source, alpha, crop, box, grid, threshold=0.5):
    """`source` inside the token rectangle `crop` (r0, r1, c0, c1), rescaled into `box`
    (top, left, height, width in tokens, anchored bottom-centre) and alpha-blended onto
    `base`. -> (image, tokens the matte covers > threshold).
    """
    S = base.shape[-1]
    U = S // grid
    r0, r1, c0, c1 = crop
    top, left, bh, bw = box
    scale = min(bh / (r1 - r0), bw / (c1 - c0))
    ph, pw = max(2, round((r1 - r0) * scale * U)), max(2, round((c1 - c0) * scale * U))
    y, x = int(round((top + bh) * U - ph)), int(round((left + bw / 2) * U - pw / 2))
    patch = source[:, :, r0 * U : r1 * U, c0 * U : c1 * U]
    patch = F.interpolate(
        patch,
        size=(ph, pw),
        mode="bicubic",
        align_corners=False,
        antialias=bool(ph < patch.shape[-2]),
    ).clamp(-1, 1)
    matte = F.interpolate(
        alpha[:, :, r0 * U : r1 * U, c0 * U : c1 * U],
        size=(ph, pw),
        mode="bilinear",
        align_corners=False,
    )
    y0, x0, y1, x1 = max(0, y), max(0, x), min(S, y + ph), min(S, x + pw)
    out, cover = base.clone(), torch.zeros(1, 1, S, S, device=base.device)
    if y1 > y0 and x1 > x0:
        p, m = (
            patch[..., y0 - y : y1 - y, x0 - x : x1 - x],
            matte[..., y0 - y : y1 - y, x0 - x : x1 - x],
        )
        out[..., y0:y1, x0:x1] = out[..., y0:y1, x0:x1] * (1 - m) + p * m
        cover[..., y0:y1, x0:x1] = m
    return out, F.adaptive_avg_pool2d(cover, (grid, grid))[0, 0] > threshold


def pick_subject(prob, point, num_objects):
    """The subject at `point` from token-level class probabilities [classes, T, T]:
    (mask [T, T], object class or None)."""
    T = prob.shape[-1]
    r, c = min(int(point[1] * T), T - 1), min(int(point[0] * T), T - 1)
    near = torch.zeros(T, T, dtype=torch.bool, device=prob.device)
    for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        if 0 <= r + dr < T and 0 <= c + dc < T:
            near[r + dr, c + dc] = True
    cls = int(prob[:num_objects][:, near].sum(1).argmax())
    mask = (prob.argmax(0) == cls) | (prob[cls] > 0.35)

    def at_point(m):
        comps = [k for k in components(m) if int(k.sum()) >= 3]
        hit = [k for k in comps if bool(k[r, c])] or [
            k for k in comps if bool(dilate(k, 2)[r, c])
        ]
        return hit[0] if hit else None

    found = at_point(mask) if float(prob[cls, r, c]) > 0.1 or bool(mask[r, c]) else None
    if found is not None:
        return fill_holes(found), cls
    any_object = prob[:num_objects].sum(0)
    for t in (0.5, 0.3):
        found = at_point(any_object > t)
        if found is not None:
            return fill_holes(found), None
    found = torch.zeros(T, T, dtype=torch.bool, device=prob.device)
    found[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2] = True
    return found, None


class Editor:
    """Zero-shot edits with a S3Pipeline: `select` a subject, then `delete`, `move`,
    `resize` or `background`.

    `seed` seeds the noise generator directly; `angle` is the re-noising angle in
    degrees.
    """

    def __init__(self, pipe):
        self.pipe = pipe
        self.grid = pipe.config["generator"]["grid_size"]
        self.classes = pipe.config["seg_classes"]
        self.num_objects = pipe.config["seg_num_objects"]
        self.water = pipe.config["seg_water_classes"]

    def _flat(self, grid):
        return grid.reshape(1, self.grid * self.grid, -1)

    def _where(self, mask, a, b):
        return torch.where(mask.flatten()[None, :, None], a, b)

    def _noise(self, seed):
        return gaussian(seed, self.pipe.num_tokens, self.pipe.latent_dim).to(
            self.pipe.device
        )

    def _decode(self, latents, caption=None):
        """The image of edited latents: a mix of generated and copied tokens, put back
        on the sphere."""
        return self.pipe.decode(spherify(latents), caption)[0]

    @torch.no_grad()
    def select(self, image, point, noun=None):
        """The subject at `point` (x, y in [0, 1] from the top-left corner) of a PIL
        image. `noun` names the subject in new-background captions (default: its class).
        """
        if not all(0 <= p <= 1 for p in point):
            raise ValueError(
                f"point {tuple(point)} must be fractions of the width and height"
            )
        T = self.grid
        x = image_tensor(image, self.pipe.image_size)[None].to(self.pipe.device)
        latents = self.pipe.encode(x)
        prob = F.adaptive_avg_pool2d(self.pipe.segment(latents), (T, T))[0]
        lab = prob.argmax(0)
        core, cls = pick_subject(prob, point, self.num_objects)
        if noun is None:
            noun = (
                "an object"
                if cls is None
                else ("an " if self.classes[cls][0] in "aeiou" else "a ")
                + self.classes[cls]
            )
        support = support_class(lab, core, self.num_objects)
        on_water = support is not None and self.classes[support] in self.water
        hole = dilate(core, 1)
        hole = hole | contact(hole, 2)
        if on_water:
            hole = hole | mirror_below(core)
        return SimpleNamespace(
            image=x,
            latents=latents,
            tokens=latents[0].view(T, T, -1),
            prob=prob,
            lab=lab,
            core=core,
            cls=cls,
            noun=noun,
            support=support,
            hole=dilate(hole, 1),
            others=(lab < self.num_objects) & ~dilate(core, 2),
            source_ok=(lab >= self.num_objects) & ~dilate(lab < self.num_objects, 1),
        )

    def _place(self, s, canvas, pasted, kept, source, vacated, seam, seed, angle):
        free = (seam | pasted | vacated) & ~kept
        out = self.pipe.predict(renoise(self._flat(canvas), self._noise(seed), angle))
        return self._decode(
            self._where(kept, source, self._where(free, out, s.latents))
        )

    @torch.no_grad()
    def delete(self, s, seed=0, angle=85.0):
        canvas = mirror_fill(s.tokens, s.hole, s.source_ok)
        out = self.pipe.predict(renoise(self._flat(canvas), self._noise(seed), angle))
        return self._decode(self._where(s.hole, out, s.latents))

    @torch.no_grad()
    def move(self, s, seed=0, angle=85.0, shift=None):
        """Move the subject sideways by `shift` token columns (default: the largest
        valid shift)."""
        if shift is not None and shift != int(shift):
            raise ValueError("shift is a whole number of token columns")
        dx = (
            auto_shift(s.core, s.lab, s.others, s.support)
            if shift is None
            else int(shift)
        )
        if dx == 0:
            raise ValueError("no room to move this subject sideways")
        new, moved = shift_cols(s.core, dx), shift_cols(s.tokens, dx)
        canvas = mirror_fill(s.tokens, s.hole, s.source_ok)
        canvas[new] = moved[new]
        seam = (ring(new, 1) | contact(new, 2)) & ~new
        return self._place(
            s, canvas, new, new, self._flat(moved), s.hole & ~new, seam, seed, angle
        )

    @torch.no_grad()
    def resize(self, s, scale, seed=0, angle=85.0):
        """Rescale the subject about its ground contact: bigger with 1.35, smaller with
        0.7."""
        T, S = self.grid, self.pipe.image_size
        r0, r1, c0, c1 = bbox(s.core)
        crop = (max(0, r0 - 1), r1, max(0, c0 - 1), min(T, c1 + 1))
        h, w = crop[1] - crop[0], crop[3] - crop[2]
        if scale > 1:
            scale = min(scale, T / h, r1 / h, T / w)
            if scale < 1.08:
                raise ValueError("no room to enlarge this subject")
        centre = min(max((crop[2] + crop[3]) / 2, w * scale / 2), T - w * scale / 2)
        box = (r1 - h * scale, centre - w * scale / 2, h * scale, w * scale)

        def up(m):
            return F.interpolate(m.float()[None, None], size=(S, S), mode="nearest")

        seg = self.pipe.segment(s.latents)
        soft = (
            seg[:, s.cls][:, None]
            if s.cls is not None
            else seg[:, : self.num_objects].sum(1, keepdim=True)
        )
        hard = seg.argmax(1, keepdim=True)
        hard = (hard == s.cls) if s.cls is not None else (hard < self.num_objects)
        alpha = (
            (
                F.interpolate(soft, size=(S, S), mode="bilinear", align_corners=False)
                - 0.3
            )
            / 0.4
        ).clamp(0, 1)
        alpha = torch.maximum(
            alpha, F.interpolate(hard.float(), size=(S, S), mode="nearest")
        ) * up(dilate(s.core, 1))
        alpha = F.avg_pool2d(F.pad(alpha, (3, 3, 3, 3), mode="replicate"), 7, 1, 0)

        pasted_image, on = composite(
            push_pull_fill(s.image, up(s.hole)), s.image, alpha, crop, box, T
        )
        if not bool(on.any()):
            raise ValueError("the rescaled subject covers no token")
        blank, full = torch.zeros_like(s.image), torch.ones_like(s.image)
        kept = erode(on, 1) if int(erode(on, 1).sum()) >= 4 else on
        covered = composite(blank, full, alpha, crop, box, T, 0.6)[1]
        if int(covered.sum()) >= 4:
            kept = covered & on
        pasted = on | composite(blank, full, alpha, crop, box, T, 0.05)[1]
        new = self.pipe.encode(pasted_image)
        canvas = mirror_fill(s.tokens, s.hole | pasted, s.source_ok)
        canvas[pasted] = new[0].view(T, T, -1)[pasted]
        seam = (ring(on, 2) | contact(on, 3) | (pasted & ~on)) & ~kept
        return self._place(
            s, canvas, pasted, kept, new, s.hole & ~pasted, seam, seed, angle
        )

    @torch.no_grad()
    def background(self, s, scene, seed=0, angle=87.0):
        """Keep the subject and its ground contact and generate a new scene around it.
        `scene` is the phrase that says where the subject now is."""
        inner = erode(s.core, 1) if int(erode(s.core, 1).sum()) >= 4 else s.core
        sure = s.core & (
            (s.prob[s.cls] if s.cls is not None else s.prob[: self.num_objects].sum(0))
            > 0.6
        )
        if int(sure.sum()) >= 4:
            inner = sure | inner
        share = float(s.core.float().mean())
        framing = (
            "Close-up photo of"
            if share > 0.25
            else ("Medium shot of" if share > 0.08 else "Wide shot of")
        )
        word = s.noun.split()[-1]
        caption = f"{framing} a single {word} {scene}, only one {word}"
        keep = s.core | contact(s.core, 1)
        canvas = torch.zeros_like(s.tokens)
        canvas[keep] = s.tokens[keep]
        out = self.pipe.predict(
            renoise(self._flat(canvas), self._noise(seed), angle), caption
        )
        return self._decode(self._where(inner, s.latents, out), caption)
