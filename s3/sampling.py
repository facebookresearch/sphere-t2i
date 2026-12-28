# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch


def spherify(z, eps=1e-6):
    """f: each sample rescaled to unit RMS over all its tokens, a point of the sphere of
    radius sqrt(N C)."""
    dims = tuple(range(1, z.ndim))
    zf = z.float()
    return (zf * torch.rsqrt(zf.square().mean(dim=dims, keepdim=True) + eps)).to(
        z.dtype
    )


def gaussian(seed, num_tokens, dim):
    """eps ~ N(0, I) of shape [1, N, C], from a CPU generator seeded with `seed`."""
    return torch.randn(
        1,
        num_tokens,
        dim,
        generator=torch.Generator(device="cpu").manual_seed(int(seed)),
    )


def starting_point(seed, num_tokens, dim):
    """The starting point u_0 of one image, fixed by its seed."""
    return spherify(gaussian(seed, num_tokens, dim))[0]


def renoise(latents, noise, angle):
    """Latents rotated towards a noise direction by `angle` degrees on the sphere; 90
    degrees is pure noise."""
    if angle >= 90.0:
        return spherify(noise.float())
    return spherify(
        spherify(latents.float())
        + math.tan(math.radians(angle)) * spherify(noise.float())
    )


@torch.no_grad()
def one_step(generator, seq, pooled, mask, u, null=None):
    """One-step generation: a point of the sphere, such as the starting noise, and a
    caption become a latent in a single generator call."""
    return spherify(generator(u, seq, pooled, mask, null))


@torch.no_grad()
def guided_step(generator, seq, pooled, mask, u, cfg):
    """`one_step` with classifier-free guidance: each row is generated with and without
    its caption."""
    b = u.shape[0]
    no_caption = torch.arange(2 * b, device=u.device) >= b
    cond, uncond = generator(
        torch.cat([u, u]),
        torch.cat([seq, seq]),
        torch.cat([pooled, pooled]),
        torch.cat([mask, mask]),
        null=no_caption,
    ).chunk(2)
    return spherify(uncond + cfg * (cond - uncond))


@torch.no_grad()
def multi_step(
    generator,
    seq,
    pooled,
    mask,
    u0,
    steps,
    renoise_magnitude,
    cfg=1.0,
    null=None,
    first=None,
):
    """Generation in `steps` steps. The first starts from the starting point `u0`, each
    further one from the latest latent re-noised along `u0`. `cfg` above 1 adds
    classifier-free guidance to every step.

    `first` is a generator output for `u0` to continue from: all `steps` then follow it.
    """
    if steps < 1 and first is None:
        raise ValueError(f"steps must be at least 1, got {steps}")

    def next_latent(u):
        if cfg == 1.0:
            return one_step(generator, seq, pooled, mask, u, null)
        return guided_step(generator, seq, pooled, mask, u, cfg)

    if first is None:
        u = u0
    else:
        latent = spherify(first)
        u = spherify(latent + renoise_magnitude * u0)
    for _ in range(steps):
        latent = next_latent(u)
        u = spherify(latent + renoise_magnitude * u0)
    return latent
