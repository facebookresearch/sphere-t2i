# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file

from .encoders import EMPTY_CAPTION, ImageEncoder, TextEncoder, image_tensor
from .models import Decoder, Generator, SegHead
from .sampling import multi_step, one_step, spherify, starting_point

ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIGS = ROOT / "model_configs"
WEIGHTS = ROOT / "weights"


def load_net(module_cls, kwargs, path, device):
    """A network with the weights of a safetensors file."""
    with torch.device("meta"):
        model = module_cls(**kwargs)
    model.load_state_dict(load_file(path), strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


def to_pil(images):
    img = (
        images.float()
        .clamp(-1, 1)
        .add(1)
        .div(2)
        .mul(255)
        .round()
        .byte()
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return [Image.fromarray(a) for a in img]


class S3Pipeline:
    """Text-to-image generation with the generator G, the decoder D and the text
    encoder; `encode` adds the image encoder E and `segment` the segmentation head, both
    loaded on first use."""

    def __init__(self, config, text, generator, decoder, device):
        self.config, self.text, self.generator, self.decoder = (
            config,
            text,
            generator,
            decoder,
        )
        self.device = torch.device(device)
        self.image_size = config["image_size"]
        self.num_tokens = config["generator"]["grid_size"] ** 2
        self.latent_dim = config["generator"]["latent_dim"]
        self.encoder = self.seg_head = None

    @classmethod
    def from_checkpoint(cls, path, device="cuda", generator=Generator):
        """The pipeline of a train.py checkpoint, or of a folder containing config.json,
        generator.safetensors and decoder.safetensors."""
        path = Path(path)
        if path.is_dir() or path.suffix == ".safetensors":
            folder = path if path.is_dir() else path.parent
            weights = folder / "generator.safetensors" if path.is_dir() else path
            config = json.loads((folder / "config.json").read_text())
            if (folder / "seg_head.safetensors").exists():
                config = {
                    **config,
                    "weights": {
                        **config.get("weights", {}),
                        "seg_head": str(folder / "seg_head.safetensors"),
                    },
                }
            generator = load_net(generator, config["generator"], weights, device)
            decoder = load_net(
                Decoder, config["decoder"], folder / "decoder.safetensors", device
            )
        else:
            blob = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            config = blob["pipeline"]
            with torch.device("meta"):
                generator = generator(**config["generator"])
            generator.load_state_dict(blob["model"], strict=True, assign=True)
            generator = generator.eval().requires_grad_(False).to(device)
            decoder = load_net(
                Decoder,
                config["decoder"],
                ROOT / config["weights"]["decoder"],
                device,
            )
        text = TextEncoder(**config["text_encoder"]).to(device)
        return cls(config, text, generator, decoder, device)

    def noise(self, seed):
        return starting_point(seed, self.num_tokens, self.latent_dim)

    def _batch(self, prompt, seed, num_images, noise):
        """Caption embeddings and starting points of a batch: `num_images` per prompt,
        image k from noise(seed + k)."""
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        if noise is None:
            noise = torch.stack(
                [self.noise(seed + k) for _ in prompts for k in range(num_images)]
            )
        else:
            num_images, rest = divmod(noise.shape[0], len(prompts))
            if rest or not num_images:
                raise ValueError(
                    f"noise has {noise.shape[0]} rows for {len(prompts)} prompt(s)"
                )
        text = self.text([p for p in prompts for _ in range(num_images)])
        return text, noise.to(self.device)

    @torch.no_grad()
    def sample(self, prompt, seed=0, steps=1, cfg=1.0, num_images=1, noise=None):
        """Text-to-image. By default one step: each image comes from a single generator
        call, without guidance. More `steps`, or `cfg` above 1 for classifier-free
        guidance, use the multi-step sampler.

        Image k of a prompt starts from noise(seed + k); `noise` [B, N, C] gives the
        starting points instead.
        """
        text, noise = self._batch(prompt, seed, num_images, noise)
        if steps == 1 and cfg == 1.0:
            latents = one_step(self.generator, *text, noise)
        else:
            latents = multi_step(
                self.generator,
                *text,
                noise,
                steps,
                self.config["sampler"]["renoise_magnitude"],
                cfg=cfg,
            )
        return to_pil(self.decoder(latents, *text))

    __call__ = sample

    @torch.no_grad()
    def predict(self, points, prompt=None):
        """The latents of one generator call on points of the sphere [B, N, C], under
        `prompt` or, without one, the null caption. Editing and layout build on this."""
        b = points.shape[0]
        seq, pooled, mask = self.text([EMPTY_CAPTION if prompt is None else prompt] * b)
        null = (
            torch.ones(b, dtype=torch.bool, device=self.device)
            if prompt is None
            else None
        )
        return one_step(self.generator, seq, pooled, mask, points.to(self.device), null)

    @torch.no_grad()
    def decode(self, latents, prompt=None):
        """Images of latents under `prompt`: one caption, one per latent, or None for
        the empty caption."""
        prompt = EMPTY_CAPTION if prompt is None else prompt
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        rows = [p for p in prompts for _ in range(latents.shape[0] // len(prompts))]
        if len(rows) != latents.shape[0]:
            raise ValueError(f"{latents.shape[0]} latents for {len(prompts)} prompt(s)")
        return to_pil(self.decoder(latents.to(self.device), *self.text(rows)))

    @torch.no_grad()
    def encode(self, images):
        """f(E(x)) of PIL images (short side of at least image_size) or of a [B, 3, H,
        W] tensor in [-1, 1]."""
        if self.encoder is None:
            self.encoder = ImageEncoder(**self.config["image_encoder"]).to(self.device)
        if not torch.is_tensor(images):
            images = torch.stack([image_tensor(im, self.image_size) for im in images])
        return spherify(self.encoder(images.to(self.device)))

    @torch.no_grad()
    def segment(self, latents):
        """Class probabilities [B, classes, 4 g, 4 g] of latents [B, N, C]; the classes
        are config["seg_classes"]."""
        if self.seg_head is None:
            seg_path = Path(
                self.config.get("weights", {}).get(
                    "seg_head", WEIGHTS / "seg_head.safetensors"
                )
            )
            self.seg_head = load_net(
                SegHead,
                self.config["seg_head"],
                seg_path,
                self.device,
            )
        return self.seg_head(latents.to(self.device))
