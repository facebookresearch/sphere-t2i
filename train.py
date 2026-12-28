# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from s3.encoders import ImageEncoder, TextEncoder
from s3.models import Decoder, DepthHead, Generator
from s3.pipeline import MODEL_CONFIGS, S3Pipeline, load_net
from s3.s3edit import S3EditGenerator
from s3.training.data import (
    ImageCaptions,
    batches,
    bucket_pattern,
    read_config,
    steps_in_bucket,
)
from s3.training.losses import Perceptual, generator_loss
from s3.training.tasks import EditingRows, EditPairs, LayoutLabels

POSITION_TABLES = {"pos_embed", "rope"}
SOURCE_PARAMETERS = {
    "source_type",
    "source_unknown",
    "layout_type",
    "layout_class",
    "layout_inst",
    "ref_index",
}


def init_weights(model):
    """The generator as a DiT with adaLN-zero."""
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            nn.init.xavier_uniform_(mod.weight)
            nn.init.zeros_(mod.bias)
    for p in (
        model.text_pos_embed,
        model.text_projector.null_kv,
        model.text_projector.null_cond,
    ):
        nn.init.normal_(p, std=0.02)
    zero = (
        [b.adaLN_modulation_image[-1] for b in model.blocks]
        + [b.adaLN_modulation_text[-1] for b in model.blocks]
        + [model.final_layer.adaLN_modulation[-1], model.final_layer.linear]
    )
    for mod in zero:
        nn.init.zeros_(mod.weight)
        nn.init.zeros_(mod.bias)
    if isinstance(model, S3EditGenerator):
        nn.init.normal_(model.layout_inst, std=0.02 / model.source_scale)


def checkpoint_blocks(model):
    """Recompute each block's activations in the backward pass instead of storing
    them."""
    for block in model.blocks:
        forward = block.forward
        block.forward = lambda *args, f=forward: (
            checkpoint(f, *args, use_reentrant=False)
            if torch.is_grad_enabled()
            else f(*args)
        )


def lr_at(step, optim, max_steps):
    """Linear warm-up, then a cosine decay to `min_lr`. The schedule starts again at
    each step listed in `restarts` and reaches `min_lr` at the next one."""
    start = max([0] + [s for s in optim.restarts if s <= step])
    end = min([max_steps] + [s for s in optim.restarts if s > step])
    step, length = step - start, end - start
    if step < optim.warmup:
        return optim.lr * (step + 1) / optim.warmup
    t = min(1.0, (step - optim.warmup) / max(1, length - optim.warmup))
    return optim.min_lr + 0.5 * (optim.lr - optim.min_lr) * (
        1.0 + math.cos(math.pi * t)
    )


def load_weights(model, path):
    """Weights from a safetensors file or a train.py checkpoint; position tables of
    another grid are not loaded. A text-to-image generator's weights fit the editing
    generator, whose source parameters then keep their initial values."""
    state = (
        load_file(path)
        if str(path).endswith(".safetensors")
        else torch.load(path, map_location="cpu", mmap=True, weights_only=True)["model"]
    )
    current = model.state_dict()
    state = {
        k: v
        for k, v in state.items()
        if k not in POSITION_TABLES or v.shape == current[k].shape
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - POSITION_TABLES - SOURCE_PARAMETERS:
        raise RuntimeError(
            f"{path} does not fit: missing {missing[:4]}, unexpected {unexpected[:4]}"
        )


def save_grid(rows, path):
    w, h = rows[0][0].size
    grid = Image.new("RGB", (w * len(rows[0]), h * len(rows)))
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            grid.paste(image, (c * w, r * h))
    grid.save(path)


def write_samples(m, steps, path):
    """A grid of the training prompts: one-step samples over `steps`-step samples."""
    save_grid([m.pipe.sample(m.prompts), m.pipe.sample(m.prompts, steps=steps)], path)


def save_checkpoint(run, step, m, opt, raw):
    blob = dict(
        step=step,
        model=m.core.state_dict(),
        optimizer=opt.state_dict(),
        pipeline=m.pipe.config,
        config=raw,
    )
    path = run / "ckpt" / f"step_{step:06d}.pt"
    torch.save(blob, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    link = run / "ckpt" / "latest.tmp"
    link.unlink(missing_ok=True)
    link.symlink_to(path.name)
    os.replace(link, run / "ckpt" / "latest.pt")


def main():
    parser = argparse.ArgumentParser(description="Train the generator")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()
    raw = read_config(args.config)
    cfg = json.loads(json.dumps(raw), object_hook=lambda d: SimpleNamespace(**d))
    editing = getattr(cfg, "editing", None)
    folder = MODEL_CONFIGS / "s3edit" if editing else MODEL_CONFIGS
    arch = json.loads((folder / "config.json").read_text())

    rank, world, local = (
        int(os.environ.get(k, d))
        for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0))
    )
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    torch.backends.cuda.matmul.fp32_precision = (
        torch.backends.cudnn.conv.fp32_precision
    ) = "tf32"

    run = Path(args.out) / cfg.name
    latest = run / "ckpt" / "latest.pt"
    blob = (
        torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
        if latest.exists()
        else None
    )
    start = blob["step"] if blob else 0
    if rank == 0:
        (run / "ckpt").mkdir(parents=True, exist_ok=True)
        (run / "samples").mkdir(exist_ok=True)
        if Path(args.config).resolve() != (run / "config.yaml").resolve():
            shutil.copy(args.config, run / "config.yaml")
        log = open(run / "log.jsonl", "a")

    torch.manual_seed(cfg.seed)
    pattern = bucket_pattern([b.weight for b in cfg.buckets])
    for i, b in enumerate(cfg.buckets):
        b.encoder = ImageEncoder(arch["image_encoder"]["name"], b.encoder_size).to(
            device
        )
        b.data = b.rows = ImageCaptions(cfg.data, b.resolution)
        if editing:
            b.rows = EditingRows(
                b.data,
                LayoutLabels(editing.layout_data, b.resolution),
                EditPairs(editing.edit_data, b.resolution),
                b.encoder_size,
                b.encoder.grid,
                arch,
                editing,
                cfg.seed,
            )
        b.steps = steps_in_bucket(i, start, pattern)
        if b.batch % world:
            raise ValueError(f"batch {b.batch} does not divide over {world} processes")
        order = batches(
            len(b.rows), b.batch // world, cfg.seed + i, rank, world, b.steps
        )
        b.loader = iter(
            DataLoader(
                b.rows,
                batch_sampler=order,
                num_workers=cfg.train.workers,
                pin_memory=True,
            )
        )
    top = max(cfg.buckets, key=lambda b: b.resolution)

    sizes = {
        name: {**arch[name], "grid_size": top.encoder.grid}
        for name in ("generator", "decoder")
    }
    core = (S3EditGenerator if editing else Generator)(**sizes["generator"])
    init_weights(core)
    if cfg.grad_checkpoint:
        checkpoint_blocks(core)
    if cfg.init and not blob:
        load_weights(core, cfg.init)
    core.to(device)
    if blob:
        core.load_state_dict(blob["model"])
    m = SimpleNamespace(
        core=core,
        perceptual=Perceptual().to(device),
        text=TextEncoder(**arch["text_encoder"]).to(device),
    )
    if editing:
        m.depth_head = load_net(
            DepthHead, arch["depth_head"], editing.depth_head, device
        )
    if not cfg.init and not blob:
        every = max(1, len(top.data) // cfg.train.stats_captions)
        captions = [r["caption"] for r in top.data.records[::every]]
        pooled = torch.cat(
            [m.text(captions[i : i + 32])[1] for i in range(0, len(captions), 32)]
        )
        core.pooled_stats.mean.copy_(pooled.mean(0))
        core.pooled_stats.std.copy_(pooled.std(0).clamp_min(1e-6))
    pipeline = {
        **arch,
        **sizes,
        "image_size": top.resolution,
        "image_encoder": {
            "name": arch["image_encoder"]["name"],
            "input_size": top.encoder_size,
        },
    }

    for b in cfg.buckets:
        b.decoder = load_net(
            Decoder,
            {**arch["decoder"], "grid_size": b.encoder.grid},
            b.decoder_weights,
            device,
        )
        if cfg.grad_checkpoint:
            checkpoint_blocks(b.decoder)
    pipeline.update(
        sampler={"renoise_magnitude": top.renoise_magnitude},
        weights={"decoder": top.decoder_weights},
    )
    m.pipe = S3Pipeline(pipeline, m.text, core, top.decoder, device)
    m.prompts = [r["caption"] for r in top.data.records[: cfg.train.sample_count]]

    opt = torch.optim.AdamW(
        core.parameters(),
        lr=cfg.optim.lr,
        betas=tuple(cfg.optim.betas),
        weight_decay=0.0,
    )
    if blob:
        opt.load_state_dict(blob["optimizer"])
        # The optimizer keeps the loaded step counters as they are: views of the
        # memory-mapped checkpoint, which would stay open for the rest of the run.
        for state in opt.state.values():
            state["step"] = state["step"].clone()
    del blob
    m.ddp = (
        DistributedDataParallel(
            core,
            device_ids=[local],
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
        if world > 1
        else core
    )

    t0, skipped = time.time(), 0
    for step in range(start, cfg.train.max_steps):
        b = cfg.buckets[pattern[step % len(pattern)]]
        rows = next(b.loader)
        images, captions = (rows["image"], rows["caption"]) if editing else rows
        images = images.to(device, non_blocking=True)
        lr = lr_at(step, cfg.optim, cfg.train.max_steps)
        for group in opt.param_groups:
            group["lr"] = lr
        loss, logs = generator_loss(
            m,
            b,
            images,
            list(captions),
            cfg,
            step,
            rank,
            world,
            rows if editing else None,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(core.parameters(), cfg.optim.grad_clip)
        if torch.isfinite(norm):
            opt.step()
        else:
            skipped += 1
            if rank == 0:
                print(f"step {step}: grad_norm {float(norm)}, no update", flush=True)

        b.steps += 1
        done = step + 1
        if rank == 0:
            if b.steps % cfg.train.log_every == 0:
                row = dict(
                    step=step,
                    bucket=b.resolution,
                    loss=loss.item(),
                    grad_norm=float(norm),
                    lr=lr,
                    **{
                        k: v.item() if torch.is_tensor(v) else v
                        for k, v in logs.items()
                    },
                    peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                    seconds=time.time() - t0,
                    skipped=skipped,
                )
                torch.cuda.reset_peak_memory_stats()
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(
                    json.dumps(
                        {
                            k: round(v, 5) if isinstance(v, float) else v
                            for k, v in row.items()
                        }
                    ),
                    flush=True,
                )
            if done % cfg.train.sample_every == 0:
                write_samples(
                    m, cfg.loss.self_steps, run / "samples" / f"step_{done:06d}.png"
                )
            if done % cfg.train.ckpt_every == 0 or done == cfg.train.max_steps:
                save_checkpoint(run, done, m, opt, raw)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
