# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import copy
import json
import random
from pathlib import Path

from s3.training.data import ImageCaptions, read_config
from s3.training.tasks import EditPairs, LayoutLabels

SAMPLE = 1000
FIELDS = {
    ImageCaptions: ("image", "caption"),
    LayoutLabels: ("image", "caption", "segments", "classes"),
    EditPairs: ("source", "image", "instruction"),
}


def check_data(kind, path, sizes):
    """A data list: every record has the fields of its `kind`, and some of `SAMPLE`
    random records load at each resolution in `sizes`."""
    try:
        data = kind(path, max(sizes))
    except OSError as error:
        raise SystemExit(f"{path}: {error}")
    except ValueError:
        for number, line in enumerate(open(path), 1):
            try:
                json.loads(line)
            except ValueError:
                raise SystemExit(f"{path}, line {number}: not valid JSON") from None
        raise
    for number, record in enumerate(data.records, 1):
        absent = [key for key in FIELDS[kind] if key not in record]
        if absent:
            raise SystemExit(f"{path}, line {number}: no '{absent[0]}' field")
    picked = random.Random(0).sample(data.records, min(SAMPLE, len(data.records)))
    for size in sizes:
        one, loaded = copy.copy(data), 0
        one.size = size
        for record in picked:
            one.records = [record]
            try:
                one[0]
                loaded += 1
            except ValueError:
                pass
        print(f"{path}: {loaded} of {len(picked)} sampled records load at {size} px")
        if not loaded:
            raise SystemExit(f"{path}: no sampled record loads at {size} px")


def main():
    parser = argparse.ArgumentParser(description="Check the data of a training run")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = read_config(args.config)
    editing = cfg.get("editing")

    steps = cfg["train"]["max_steps"]
    outside = [s for s in cfg["optim"]["restarts"] if not 0 < s < steps]
    if outside:
        raise SystemExit(f"restarts {outside} are outside the {steps} steps of the run")
    if cfg["init"] and not Path(cfg["init"]).exists():
        raise SystemExit(f"init: {cfg['init']} does not exist")

    sizes = [b["resolution"] for b in cfg["buckets"]]
    check_data(ImageCaptions, cfg["data"], sizes)
    if editing:
        check_data(LayoutLabels, editing["layout_data"], sizes)
        check_data(EditPairs, editing["edit_data"], sizes)
    print(f"ready: python train.py --config {args.config}")


if __name__ == "__main__":
    main()
