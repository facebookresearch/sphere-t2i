# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from functools import partial

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ..encoders import EMPTY_CAPTION
from ..sampling import multi_step, spherify
from .tasks import editing_inputs
from .views import caption_dropout, two_views


def latent_distance(pred, target, w_l1, w_cos):
    """(weighted L1, weighted cosine distance); the cosine is taken over the whole
    latent of a sample."""
    cos = F.cosine_similarity(pred.flatten(1), target.flatten(1), dim=1, eps=1e-6)
    return w_l1 * F.l1_loss(pred, target), w_cos * (1.0 - cos).mean()


def feature_distance(pred, target):
    """Mean cosine distance between tokens [B, N, C]."""
    return (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()


def owned(pred, target, share):
    """`pred` and `target` for a loss that owns only a `share` [B, N] of each token:
    elsewhere the target is the prediction itself and no gradient flows."""
    if share is None:
        return pred, target
    share, own = share[..., None], pred.detach()
    return share * pred + (1.0 - share) * own, share * target + (1.0 - share) * own


def grad_ratio(num, den, layer, world, max_value, eps=1e-4):
    """||d num / d layer|| / ||d den / d layer|| over the global batch."""
    g_num = torch.autograd.grad(num, layer, retain_graph=True)[0]
    g_den = torch.autograd.grad(den, layer, retain_graph=True)[0]
    if world > 1:
        both = torch.stack([g_num, g_den])
        dist.all_reduce(both)
        g_num, g_den = both / world
    return (g_num.norm() / (g_den.norm() + eps)).clamp(0.0, max_value).detach()


def backward_once(loss, at):
    """A stand-in for `loss` with the same value and the same gradient at `at`. The
    graph from `at` to `loss` is back-propagated once, here, and released."""
    slope = torch.autograd.grad(loss, at)[0]
    return loss.detach() + ((at - at.detach()) * slope).sum()


class Perceptual(nn.Module):
    """Per-sample (LPIPS-VGG + 0.1 * MSE of ConvNeXt-S logits) / 1.1 of images in [-1,
    1]."""

    def __init__(self, w_lpips=1.0, w_convnext=0.1):
        super().__init__()
        import lpips
        import torchvision

        self.w_lpips, self.w_convnext = w_lpips, w_convnext
        self.lpips = lpips.LPIPS(net="vgg", verbose=False)
        self.convnext = torchvision.models.convnext_small(
            weights=torchvision.models.ConvNeXt_Small_Weights.IMAGENET1K_V1
        )
        self.register_buffer(
            "mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        )
        self.eval().requires_grad_(False)

    def logits(self, x, size):
        x = F.interpolate(x * 0.5 + 0.5, size=size, mode="bilinear", antialias=True)
        return self.convnext((x - self.mean) / self.std)

    def forward(self, pred, target, convnext_size):
        lpips = self.lpips(pred, target).flatten(1).mean(1)
        conv = F.mse_loss(
            self.logits(pred, convnext_size),
            self.logits(target, convnext_size),
            reduction="none",
        ).mean(1)
        return (self.w_lpips * lpips + self.w_convnext * conv) / (
            self.w_lpips + self.w_convnext
        )


def ramp(step, start, length):
    """A weight that is 0 until step `start` and then rises linearly to 1 over `length`
    steps."""
    return min(1.0, max(0.0, (step - start) / max(length, 1)))


def image_distance(
    x, target, target_feats, bucket, perceptual, w_perceptual, w_feature
):
    """(weighted perceptual distance, weighted distance of image-encoder features) from
    rendered images to targets."""
    return (
        w_perceptual * perceptual(x, target, bucket.convnext_size).mean(),
        w_feature * feature_distance(bucket.encoder.features(x), target_feats),
    )


def self_compression(nets, bucket, pred_high, target, text, w):
    """L_self: the one-step prediction of the high-noise view against `target`, the
    model's own multi-step sample from the same view, compared as latents and as
    decoded images."""
    x_high = bucket.decoder(spherify(pred_high), *text)
    with torch.no_grad():
        x_target = bucket.decoder(target, *text)
        target_feats = bucket.encoder(x_target)
    self_l1, self_cos = latent_distance(pred_high, target, w.self_l1, w.self_cos)
    self_perc, self_feat = image_distance(
        x_high,
        x_target,
        target_feats,
        bucket,
        nets.perceptual,
        w.self_perceptual,
        w.self_feature,
    )
    return dict(
        self_l1=self_l1, self_cos=self_cos, self_perc=self_perc, self_feat=self_feat
    )


def generator_loss(nets, bucket, images, captions, cfg, step, rank, world, rows=None):
    """The training objective on one batch, L = L_lat + L_pix + L_self, and its terms
    for the log.

    L_lat: the low-noise view reconstructs the latent, and the high-noise view agrees
    with that prediction. L_pix: the decoded low-noise prediction matches the image.
    L_self: `self_compression`.

    `rows` is a batch of `EditingRows`, with `images` their targets and `captions` what
    the decoder reads. The generator then reads each row's source. On the tokens a
    source determines, the high-noise view is supervised by the latent itself: it
    replaces the multi-step sample there, and the agreement of the views is dropped.
    """
    w = cfg.loss
    feats = bucket.encoder(images)
    z = spherify(feats)
    high, low = two_views(z, bucket, step, rank, world)
    null = caption_dropout(
        len(captions), cfg.caption_dropout, step, rank, world, z.device
    )
    # A dropped caption is encoded as the empty one, which the decoder reads; the
    # generator takes its null caption on those rows.
    text = decoder_text = nets.text(
        [EMPTY_CAPTION if drop else c for c, drop in zip(captions, null.tolist())]
    )
    double = lambda t: torch.cat([t, t], dim=0)
    generator, sampler, free = nets.ddp, nets.core, None
    if rows is not None:
        text = nets.text(rows["text"])
        source, free = editing_inputs(
            rows, z, bucket.encoder, nets.depth_head, cfg.editing.determined_deg
        )
        doubled_source = {
            "source": double(source["source"]),
            "known": double(source["known"]),
            "layout": tuple(double(t) for t in source["layout"]),
        }
        generator, sampler = (
            partial(nets.ddp, **doubled_source),
            partial(nets.core, **source),
        )
    pred_high, pred_low = generator(
        torch.cat([high, low], dim=0),
        *(double(t) for t in text),
        double(null),
    ).chunk(2, dim=0)

    rec_l1, rec_cos = latent_distance(pred_low, z, w.rec_l1, w.rec_cos)
    con_l1, con_cos = latent_distance(
        *owned(pred_high, pred_low.detach(), free), w.con_l1, w.con_cos
    )
    x_low = bucket.decoder(spherify(pred_low), *decoder_text)
    pix_perc, pix_feat = image_distance(
        x_low, images, feats, bucket, nets.perceptual, w.pix_perceptual, w.pix_feature
    )
    rec, pix = rec_l1 + rec_cos, backward_once(pix_perc + pix_feat, pred_low)
    # The pixel loss is weighted so that its gradient on the output layer matches the
    # reconstruction's.
    pix_w = grad_ratio(
        rec, pix, nets.core.final_layer.linear.weight, world, w.pix_weight_max
    ).clamp_min(w.pix_weight_min)
    loss = rec + con_l1 + con_cos + pix_w * pix
    terms = dict(
        rec_l1=rec_l1,
        rec_cos=rec_cos,
        con_l1=con_l1,
        con_cos=con_cos,
        pix_perc=pix_perc,
        pix_feat=pix_feat,
        pix_w=pix_w,
    )

    self_w = ramp(step, w.self_start, w.self_ramp)
    if self_w > 0:
        target = multi_step(
            sampler,
            *text,
            high,
            w.self_steps - 1,
            bucket.renoise_magnitude,
            null=null,
            first=pred_high.detach(),
        )
        if free is not None:
            target = spherify(free[..., None] * target + (1.0 - free[..., None]) * z)
        own = self_compression(nets, bucket, pred_high, target, decoder_text, w)
        loss = loss + self_w * sum(own.values())
        terms.update(own, self_ramp=self_w)
    return loss, terms
