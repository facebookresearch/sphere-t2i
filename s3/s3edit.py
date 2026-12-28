# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .encoders import EMPTY_CAPTION, image_tensor
from .models import Generator
from .pipeline import S3Pipeline, to_pil
from .sampling import multi_step, one_step


class S3EditGenerator(Generator):
    """The generator fine-tuned for editing: a source image enters as a second set of
    tokens beside the point being denoised."""

    def __init__(
        self,
        layout_classes=133,
        layout_instances=64,
        ref_slots=4,
        source_scale=10.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        hidden = self.hidden
        # the source embeddings are stored divided by this
        self.source_scale = source_scale
        self.source_type = nn.Parameter(torch.zeros(1, 1, hidden))
        self.source_unknown = nn.Parameter(torch.zeros(1, 1, hidden))
        self.layout_type = nn.Parameter(torch.zeros(1, 1, hidden))
        self.layout_class = nn.Parameter(torch.zeros(layout_classes, hidden))
        self.layout_inst = nn.Parameter(torch.zeros(layout_instances, hidden))
        self.ref_index = nn.Parameter(torch.zeros(ref_slots, hidden))

    def forward(
        self, x, seq, pooled, mask, null=None, source=None, known=None, layout=None
    ):
        """`source` [B, N, C] latents, read where `known` [B, N]; `layout` = (class,
        instance) [B, N], -1 = none. Without a source this is the text-to-image
        generator."""
        if source is None:
            return super().forward(x, seq, pooled, mask, null)
        B, N, _ = x.shape
        c, cond, mask = self.caption(seq, pooled, mask, null)
        kind = self.source_type * self.source_scale
        tokens = torch.where(
            known[..., None],
            self.x_embedder(source) + self.pos_embed + kind,
            self.pos_embed + kind + self.source_unknown * self.source_scale,
        )
        given = known
        if layout is not None:
            cls, inst = layout
            placed = (cls >= 0) & ~known
            what = (
                self.layout_type
                + self.layout_class[cls.clamp(min=0)]
                + self.layout_inst[inst.clamp(min=0)]
            )
            tokens = torch.where(
                placed[..., None],
                self.pos_embed + kind + what * self.source_scale,
                tokens,
            )
            given = known | placed
        # A row without any known or layout token hides its whole source and computes
        # plain text-to-image.
        keep = torch.cat(
            [
                torch.ones(B, N, dtype=torch.bool, device=x.device),
                given.any(dim=1, keepdim=True).expand(B, N),
            ],
            dim=1,
        )
        attn_mask = self.attention_mask(mask, keep, x)
        h = torch.cat([self.x_embedder(x) + self.pos_embed, tokens], dim=1)
        rope = self.rope.expand(B, -1, -1).repeat(1, 2, 1)
        return self.final_layer(
            self.transformer(h, c, cond, rope, attn_mask)[:, :N], cond.squeeze(1)
        )


def fit(image, size):
    """A PIL mask or map in the geometry of image_tensor: the short side to `size`
    (nearest), centre-cropped."""
    return TF.center_crop(
        TF.resize(image, size, interpolation=InterpolationMode.NEAREST), [size, size]
    )


def known_tokens(unknown, size, grid, threshold):
    """[S, S] mask of the pixels to generate -> [N] tokens that stay known: at most
    `threshold` of the patch, at the image encoder's input `size`."""
    area = F.interpolate(unknown[None, None].float(), size=(size, size), mode="area")
    return (F.avg_pool2d(area, size // grid)[0, 0] <= threshold).flatten()


def segment_tokens(segments, grid):
    """[S, S] segment ids, 0 for nothing -> [N]: for each token the segment that covers
    most of its patch, 0 where nothing does."""
    size = segments.shape[0]
    blocks = segments.view(grid, size // grid, grid, size // grid)
    ids = segments.unique()
    ids = ids[ids > 0]
    if not len(ids):
        return torch.zeros(grid * grid, dtype=torch.long)
    count, best = torch.stack([(blocks == k).sum(dim=(1, 3)) for k in ids]).max(dim=0)
    return torch.where(count >= (blocks == 0).sum(dim=(1, 3)), ids[best], 0).flatten()


def stretch(depth):
    """Depth maps [..., H, W], larger for nearer points -> grey images [..., 3, H, W] in
    [-1, 1], each stretched between its low and high percentiles."""
    flat = depth.flatten(-2)
    lo = torch.quantile(flat, 0.02, dim=-1)[..., None, None]
    hi = torch.quantile(flat, 0.98, dim=-1)[..., None, None]
    grey = ((depth - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    return grey.unsqueeze(-3).expand(*depth.shape[:-2], 3, -1, -1) * 2.0 - 1.0


class S3EditPipeline(S3Pipeline):
    """`inpaint`, `outpaint`, `layout`, `depth` and `edit` with the fine-tuned
    generator, each returning one PIL image. Images, masks and maps are PIL images."""

    @classmethod
    def from_checkpoint(cls, path, device="cuda"):
        """The pipeline of a train.py checkpoint or weights folder of the fine-tuned
        generator."""
        return super().from_checkpoint(path, device, S3EditGenerator)

    def _known(self, unknown):
        return known_tokens(
            unknown,
            self.config["image_encoder"]["input_size"],
            self.config["generator"]["grid_size"],
            self.config["mask_threshold"],
        )

    def _prompt(self, task, caption):
        return f"{self.config['task_prefix'][task]} {caption}"

    @torch.no_grad()
    def _run(self, prompt, caption, seed, steps, source, known, layout=None):
        """`prompt` goes to the generator and `caption` to the decoder; `source` [3, S,
        S] is read on its `known` [N] tokens."""
        known = known[None].to(self.device)
        latents = torch.zeros(1, self.num_tokens, self.latent_dim, device=self.device)
        if known.any():
            latents = self.encode(source[None]) * known[..., None]
        if layout is not None:
            layout = tuple(t[None].to(self.device) for t in layout)
        noise = self.noise(seed)[None].to(self.device)
        generator = partial(self.generator, source=latents, known=known, layout=layout)
        text = self.text([prompt])
        if steps == 1:
            latents = one_step(generator, *text, noise)
        else:
            latents = multi_step(
                generator,
                *text,
                noise,
                steps,
                self.config["sampler"]["renoise_magnitude"],
            )
        return to_pil(self.decoder(latents, *self.text([caption])))[0]

    def inpaint(self, image, mask, caption, seed=0, steps=1, task="inpaint"):
        """Generate the white region of `mask`; `caption` describes the whole result."""
        unknown = TF.to_tensor(fit(mask.convert("L"), self.image_size))[0] > 0.5
        source = torch.where(unknown, 0.0, image_tensor(image, self.image_size))
        return self._run(
            self._prompt(task, caption),
            caption,
            seed,
            steps,
            source,
            self._known(unknown),
        )

    def outpaint(self, image, mask, caption, seed=0, steps=1):
        """Extend the image over the white region of `mask`: inpainting under the
        outpainting task prefix."""
        return self.inpaint(image, mask, caption, seed, steps, task="outpaint")

    def layout(
        self, segments, classes, caption, seed=0, steps=1, image=None, pixels=()
    ):
        """Generate `caption` on a segment map, an image of segment ids with 0 for
        nothing. `classes` maps each id to a name in config["seg_classes"]. The segments
        in `pixels` are given as the pixels of `image` instead.
        """
        size, grid = self.image_size, self.config["generator"]["grid_size"]
        classes = {int(k): name for k, name in classes.items()}
        pixels = [int(k) for k in pixels]
        seg = torch.from_numpy(np.array(fit(segments, size))).long()
        if not (seg > 0).any():
            raise ValueError("the segment map is empty")
        token = segment_tokens(seg, grid)
        source, known = torch.zeros(3, size, size), torch.zeros(
            grid * grid, dtype=torch.bool
        )
        if pixels:
            shown = torch.isin(seg, torch.tensor(list(pixels)))
            source, known = torch.where(
                shown, image_tensor(image, size), 0.0
            ), self._known(~shown)
        cls = torch.full((grid * grid,), -1)
        inst = cls.clone()
        for slot, k in enumerate(sorted(k for k in classes if (token == k).any())):
            if k not in pixels:
                here = (token == k) & ~known
                cls[here] = self.config["seg_classes"].index(classes[k])
                inst[here] = slot % self.config["generator"]["layout_instances"]
        return self._run(
            self._prompt("layout", caption),
            caption,
            seed,
            steps,
            source,
            known,
            (cls, inst),
        )

    def depth(self, depth, caption, seed=0, steps=1):
        """Generate `caption` on a depth map: a grey image, near = white. Only the order
        of its values matters."""
        grey = (image_tensor(depth, self.image_size).mean(dim=0) + 1) / 2
        return self._run(
            self._prompt("depth", caption),
            caption,
            seed,
            steps,
            stretch(grey),
            torch.ones(self.num_tokens, dtype=torch.bool),
        )

    def edit(self, image, instruction, seed=0, steps=1):
        """Apply `instruction` to the image."""
        return self._run(
            instruction,
            EMPTY_CAPTION,
            seed,
            steps,
            image_tensor(image, self.image_size),
            torch.ones(self.num_tokens, dtype=torch.bool),
        )
