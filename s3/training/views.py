# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch

from ..sampling import spherify

# Each random choice of a training step draws from its own stream. The noise has one
# stream per rank; the other choices are shared by all ranks.
STREAMS = {"high": 1, "low": 2, "above_cap": 3, "caption": 4, "noise": 5}


def quantiles(n, step, rank, world, stream, device):
    """This rank's n entries of a jittered, shuffled quantile grid over the global
    batch, from the named stream."""
    total = n * world
    seed = step * len(STREAMS) + STREAMS[stream]
    g = torch.Generator(device=device).manual_seed(seed)
    q = (
        torch.arange(total, device=device, dtype=torch.float64)
        + torch.rand(total, device=device, generator=g, dtype=torch.float64)
    ) / total
    eps = torch.finfo(q.dtype).eps
    return q[torch.randperm(total, generator=g, device=device)].clamp(eps, 1.0 - eps)[
        rank * n : (rank + 1) * n
    ]


def two_views(z, bucket, step, rank, world):
    """v_hi = f(z + sigma eps) and v_lo = f(z + sigma' eps) for latents z [B, N, C].

    sigma = u_hi tan(theta_max) and sigma' = u_lo tan(theta_max), with u_hi >= u_lo
    logit-normal. For a fraction `above_cap` of the rows, u_hi instead maps sigma
    linearly onto [tan(theta_max), tan(theta_top)].
    """
    n, dev = z.shape[0], z.device
    u = [
        torch.sigmoid(
            (
                math.sqrt(2.0)
                * torch.erfinv(2.0 * quantiles(n, step, rank, world, s, dev) - 1.0)
            ).float()
            * bucket.logit_std
            + bucket.logit_mean
        )
        for s in ("high", "low")
    ]
    high, low = torch.maximum(*u), torch.minimum(*u)
    cap = math.tan(math.radians(bucket.cap_deg))
    above = quantiles(n, step, rank, world, "above_cap", dev) < bucket.above_cap
    high = torch.where(
        above, 1.0 + high * (math.tan(math.radians(bucket.top_deg)) / cap - 1.0), high
    )
    seed = (step * world + rank) * len(STREAMS) + STREAMS["noise"]
    eps = torch.randn(
        z.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(seed)
    )
    return tuple(spherify(z + s.view(-1, 1, 1) * cap * eps) for s in (high, low))


def caption_dropout(n, p, step, rank, world, device):
    """The rows whose caption is dropped."""
    return quantiles(n, step, rank, world, "caption", device) < p
