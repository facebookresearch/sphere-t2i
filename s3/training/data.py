# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import re
from pathlib import Path

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from ..encoders import image_tensor


class ConfigLoader(yaml.SafeLoader):
    """Reads numbers such as 1e-4, which PyYAML takes for text without a dot."""


ConfigLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$"),
    list("-+0123456789."),
)


def read_config(path):
    return yaml.load(Path(path).read_text(), Loader=ConfigLoader)


class ImageCaptions(Dataset):
    """A jsonl of {"image": path relative to the jsonl, "caption": text}; unreadable or
    too small images are skipped."""

    def __init__(self, path, size):
        self.root, self.size = Path(path).parent, size
        self.records = [json.loads(line) for line in open(path)]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        for i in range(index, index + len(self)):
            record = self.records[i % len(self)]
            try:
                with Image.open(self.root / record["image"]) as image:
                    if min(image.size) >= self.size:
                        return image_tensor(image, self.size), record["caption"]
            except OSError:
                pass
        raise ValueError(f"no readable image of at least {self.size} px in {self.root}")


def batches(n, batch, seed, rank, world, start=0):
    """Endless index batches of one rank; the order is a function of the seed, so
    `start` resumes it exactly."""
    per_epoch = n // (batch * world)
    if not per_epoch:
        raise ValueError(f"{n} records cannot fill a global batch of {batch * world}")
    epoch, position = divmod(start, per_epoch)
    while True:
        order = torch.randperm(
            n, generator=torch.Generator().manual_seed(seed + epoch)
        ).tolist()
        for i in range(position, per_epoch):
            first = (i * world + rank) * batch
            yield order[first : first + batch]
        epoch, position = epoch + 1, 0


def bucket_pattern(counts):
    """Bucket indices, bucket i `counts[i]` times, each spread at equal intervals."""
    slots = [((j + 0.5) / n, i) for i, n in enumerate(counts) for j in range(n)]
    return [i for _, i in sorted(slots)]


def steps_in_bucket(index, step, pattern):
    """How many of the first `step` steps went to bucket `index`."""
    full, rest = divmod(step, len(pattern))
    return full * pattern.count(index) + pattern[:rest].count(index)
