# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from s3 import Editor, Painter, S3EditPipeline, S3Pipeline

SCALES = {"bigger": 1.35, "smaller": 0.7}
S3EDIT_INPUTS = {
    "edit": ("image", "instruction"),
    "inpaint": ("image", "mask", "caption"),
    "outpaint": ("image", "mask", "caption"),
    "layout": ("segments", "classes", "caption"),
    "depth": ("depth", "caption"),
}


def prompt_folder(prompt, words=3):
    """A folder name for a prompt: its first words and a short hash of the full text."""
    name = "_".join(re.findall(r"[a-z0-9]+", prompt.lower())[:words])
    return f"{name}_{hashlib.sha1(prompt.encode()).hexdigest()[:8]}"


def image_folder(path):
    """A folder name for an image file: its name and a short hash of its contents."""
    digest = hashlib.sha1(Path(path).read_bytes()).hexdigest()
    return f"{Path(path).stem}_{digest[:8]}"


def settings_folder(**settings):
    """A folder name for sampling settings: each one spelled out, and a short hash of
    all of them."""
    digest = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    names = "_".join(f"{name}{value:g}" for name, value in settings.items())
    return f"{names}_{digest[:8]}"


def sample(args):
    """Text-to-image generation"""
    pipe = S3Pipeline.from_checkpoint(args.checkpoint, args.device)
    settings = settings_folder(steps=args.steps, cfg=args.cfg)
    folder = Path(args.out) / prompt_folder(args.prompt) / settings
    folder.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        image = pipe.sample(args.prompt, seed, args.steps, args.cfg)[0]
        image.save(folder / f"seed_{seed}.png")
    print(f"{folder}: {len(args.seeds)} image(s)")


def s3edit(args):
    """Editing with the fine-tuned model: an instruction, inpainting, outpainting,
    layout control or depth control"""
    pipe = S3EditPipeline.from_checkpoint(args.checkpoint, args.device)
    task, caption, steps = args.task, args.caption, args.steps
    if task == "edit":
        name = prompt_folder(args.instruction)
    else:
        name = f"{task}_{prompt_folder(caption)}"
    folder = Path(args.out) / image_folder(getattr(args, S3EDIT_INPUTS[task][0]))
    folder = folder / name / settings_folder(steps=steps)
    folder.mkdir(parents=True, exist_ok=True)
    image, mask, segments, depth = (
        Image.open(path) if path else None
        for path in (args.image, args.mask, args.segments, args.depth)
    )
    classes = dict(pair.split("=", 1) for pair in args.classes or [])
    for seed in args.seeds:
        if task == "edit":
            result = pipe.edit(image, args.instruction, seed, steps)
        elif task == "inpaint":
            result = pipe.inpaint(image, mask, caption, seed, steps)
        elif task == "outpaint":
            result = pipe.outpaint(image, mask, caption, seed, steps)
        elif task == "layout":
            result = pipe.layout(
                segments, classes, caption, seed, steps, image, args.pixels
            )
        else:
            result = pipe.depth(depth, caption, seed, steps)
        result.save(folder / f"seed_{seed}.png")
    print(f"{folder}: {len(args.seeds)} image(s)")


def edit(args):
    """Zero-shot editing of the subject at a point of an image"""
    pipe = S3Pipeline.from_checkpoint(args.checkpoint, args.device)
    editor = Editor(pipe)
    subject = editor.select(Image.open(args.image), args.point, args.noun)
    name, angle = args.op, args.angle
    if args.op == "background":
        name, angle = f"background_{prompt_folder(args.scene)}", args.background_angle
    folder = Path(args.out) / image_folder(args.image) / name
    folder = folder / settings_folder(angle=angle)
    folder.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        if args.op == "delete":
            image = editor.delete(subject, seed, angle)
        elif args.op == "move":
            image = editor.move(subject, seed, angle)
        elif args.op == "background":
            image = editor.background(subject, args.scene, seed, angle)
        else:
            image = editor.resize(subject, SCALES[args.op], seed, angle)
        image.save(folder / f"seed_{seed}.png")
    print(f"{folder}: {len(args.seeds)} image(s)")


def layout(args):
    """Zero-shot layout control: a reference image, or without one the model's own
    sample of the caption, repainted onto class maps"""
    pipe = S3Pipeline.from_checkpoint(args.checkpoint, args.device)
    painter = Painter(pipe)
    name = image_folder(args.image) if args.image else prompt_folder(args.caption)
    folder = Path(args.out) / name / settings_folder(angle=args.angle)
    folder.mkdir(parents=True, exist_ok=True)
    if args.image:
        reference = painter.read(Image.open(args.image), args.caption)
    for seed in args.seeds:
        if not args.image:
            reference = painter.reference(args.caption, seed)
            reference.image.save(folder / f"seed_{seed}_reference.png")
        for path in args.map:
            class_map = np.array(Image.open(path))
            painted = painter.paint(reference, class_map, seed, args.angle)
            painted.save(folder / f"seed_{seed}_{Path(path).stem}.png")
    print(f"{folder}: {len(args.seeds) * len(args.map)} image(s)")


def main():
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--out", default="outputs")
    shared.add_argument(
        "--checkpoint",
        required=True,
        help="a train.py checkpoint or weights folder",
    )
    shared.add_argument("--device", default="cuda")
    shared.add_argument("--seeds", type=int, nargs="+", default=[0])
    shared.add_argument("--steps", type=int, default=1)

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    options = commands.add_parser("sample", parents=[shared])
    options.add_argument("--prompt", required=True)
    options.add_argument("--cfg", type=float, default=1.0)

    options = commands.add_parser("s3edit", parents=[shared])
    options.add_argument("--task", default="edit", choices=list(S3EDIT_INPUTS))
    options.add_argument("--image")
    options.add_argument("--instruction")
    options.add_argument("--caption")
    options.add_argument("--mask")
    options.add_argument("--segments")
    options.add_argument("--classes", nargs="+")
    options.add_argument("--pixels", type=int, nargs="+", default=[])
    options.add_argument("--depth")

    options = commands.add_parser("edit", parents=[shared])
    options.add_argument("--image", required=True)
    options.add_argument("--point", type=float, nargs=2, required=True)
    options.add_argument(
        "--op",
        required=True,
        choices=["delete", "move", "bigger", "smaller", "background"],
    )
    options.add_argument("--scene")
    options.add_argument("--noun")
    options.add_argument("--angle", type=float, default=85.0)
    options.add_argument("--background-angle", type=float, default=87.0)

    options = commands.add_parser("layout", parents=[shared])
    options.add_argument("--image")
    options.add_argument("--caption", required=True)
    options.add_argument("--map", nargs="+", required=True)
    options.add_argument("--angle", type=float, default=80.0)

    args = parser.parse_args()
    if args.command == "sample":
        sample(args)
    if args.command == "s3edit":
        needed = S3EDIT_INPUTS[args.task] + (("image",) if args.pixels else ())
        missing = [name for name in needed if getattr(args, name) is None]
        if missing:
            parser.error(f"--task {args.task} needs --" + ", --".join(missing))
        s3edit(args)
    if args.command == "edit":
        if args.op == "background" and not args.scene:
            parser.error("--op background needs --scene")
        edit(args)
    if args.command == "layout":
        layout(args)


if __name__ == "__main__":
    main()
