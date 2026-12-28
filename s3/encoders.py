# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

# Prompt template of Qwen-Image.
TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and "
    "background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

EMPTY_CAPTION = " "


def caption_pool(seq, mask, suffix_len):
    """Mean of the caption's token states, without the chat template's closing
    tokens."""
    m = mask.clone()
    lens = m.long().sum(dim=1)
    for b in range(m.shape[0]):
        hi = int(lens[b])
        lo = max(0, hi - suffix_len)
        m[b, (1 if lo <= 0 else lo) : hi] = 0
    w = m.to(seq.dtype).unsqueeze(-1)
    return (seq * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)


class TextEncoder(nn.Module):
    """Captions -> (token states [B, T, 2048], pooled [B, 2048], mask [B, T]) of the
    Qwen3-VL-2B language body."""

    def __init__(self, name="Qwen/Qwen3-VL-2B-Instruct", revision=None, max_tokens=256):
        super().__init__()
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        path = (
            name if os.path.isdir(name) else snapshot_download(name, revision=revision)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        prefix, _, suffix = TEMPLATE.partition("{}")
        self.prefix_len = len(
            self.tokenizer(prefix, add_special_tokens=False)["input_ids"]
        )
        self.suffix_len = len(
            self.tokenizer(suffix, add_special_tokens=False)["input_ids"]
        )
        self.max_tokens = max_tokens
        vlm, info = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.float32, output_loading_info=True
        )
        missing = [k for k in info.get("missing_keys", []) if "language_model" in k]
        if missing:
            raise RuntimeError(
                f"{name}: {len(missing)} language-model weights missing, "
                f"e.g. {missing[0]}"
            )
        self.model = vlm.model.language_model.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, captions):
        batch = self.tokenizer(
            [TEMPLATE.format(c) for c in captions],
            padding="longest",
            truncation=True,
            max_length=self.max_tokens + self.prefix_len,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        batch = {k: v.to(device) for k, v in batch.items()}
        seq = self.model(**batch).last_hidden_state.float()[:, self.prefix_len :]
        mask = batch["attention_mask"][:, self.prefix_len :]
        return seq, caption_pool(seq, mask, self.suffix_len), mask


def image_tensor(image, size):
    """PIL image -> [3, size, size] in [-1, 1]: the short side resized to `size`, then
    centre-cropped."""
    if min(image.size) < size:
        raise ValueError(
            f"image {image.size} is smaller than {size} px on its short side; "
            "it is never upsampled"
        )
    image = TF.resize(
        image.convert("RGB"),
        size,
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return TF.to_tensor(TF.center_crop(image, [size, size])) * 2.0 - 1.0


class ImageEncoder(nn.Module):
    """E: images in [-1, 1] -> patch tokens [B, N, 768]; 32 x 32 tokens at 448 px, 16 x
    16 at 224 px."""

    def __init__(self, name="vit_base_patch14_reg4_dinov2.lvd142m", input_size=448):
        super().__init__()
        import timm

        self.model = timm.create_model(
            name, pretrained=True, num_classes=0, img_size=input_size
        )
        norm = self.model.norm
        self.model.norm = nn.LayerNorm(
            norm.normalized_shape, eps=norm.eps, elementwise_affine=False
        )
        self.model.eval().requires_grad_(False)
        self.input_size = input_size
        self.grid = input_size // self.model.patch_embed.patch_size[0]
        self.register_buffer(
            "pixel_mean",
            torch.tensor(self.model.default_cfg["mean"]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(self.model.default_cfg["std"]).view(1, 3, 1, 1),
            persistent=False,
        )

    def features(self, images):
        s = self.input_size
        if images.shape[-2:] != (s, s):
            images = F.interpolate(
                images,
                size=(s, s),
                mode="bicubic",
                align_corners=False,
                antialias=False,
            )
        x = ((images.float() + 1.0) * 0.5 - self.pixel_mean) / self.pixel_std
        return self.model.forward_features(x)[:, self.model.num_prefix_tokens :]

    @torch.no_grad()
    def forward(self, images):
        return self.features(images)
