# Sphere Encoders for One-Step Text-to-Image Generation

[![arXiv](https://img.shields.io/badge/arXiv-2612.06311-b31b1b.svg)](https://arxiv.org/abs/2612.06311)
[![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://sphere-encoder.github.io/t2i)

<br>
<p align="center">
  <img src="assets/teaser.png" width="100%" align="middle">
</p>
<br>

This repository contains the PyTorch code for **S3**, a single-step sphere encoder for text-to-image generation and editing.

## Install

```bash
bash setup.sh
conda activate s3
```

The setup script creates a conda environment named `s3` and installs the requirements.

## Training

Prepare a dataset list file at `data/train/captions.jsonl`. Each line should follow this format, with the image path relative to the list file:

```json
{"image": "images/000001.jpg", "caption": "A red apple lying on green grass in an orchard."}
```

Before training, run the preflight script to check your dataset:

```bash
python preflight.py --config configs/generator_256.yaml
```

To train the generator from scratch at 256x256, run the following command:

```bash
python train.py --config configs/generator_256.yaml
```

To train on `N` GPUs, launch it with `torchrun --nproc_per_node=N train.py --config configs/generator_256.yaml`. The batch size in the config is the total over all GPUs.

A folder named `./runs/` will be created to store everything related to training:

```bash
./runs/
|── generator_256
    |── ckpt         # checkpoints
    |── samples      # sample grids
    |── config.yaml  # configuration
    |── log.jsonl    # training log
```

Running the same command again resumes from the latest checkpoint.

To run the mixed-resolution stage at 256x256 and 512x512:

```bash
python preflight.py --config configs/generator_512.yaml
python train.py --config configs/generator_512.yaml
```

## Text-to-Image Generation

To generate images with a trained generator, run the following command:

```bash
python inference.py sample \
  --checkpoint runs/generator_512/ckpt/latest.pt \
  --prompt "A white ceramic teapot and two lemon slices on a sunlit white marble kitchen counter."
```

Output images can be found in `./outputs/`, which will look like:

<p align="center">
  <img src="assets/generation_result.png" width="384" align="middle">
</p>

## Zero-Shot Editing

To edit the subject at a point of an image, given as fractions of its width and height, run the following command:

```bash
# --op can be delete, move, bigger, or smaller
python inference.py edit \
  --checkpoint runs/generator_512/ckpt/latest.pt \
  --image assets/elephant.png \
  --point 0.484 0.609 \
  --op delete
```

To place the subject in a new scene:

```bash
python inference.py edit \
  --checkpoint runs/generator_512/ckpt/latest.pt \
  --image assets/elephant.png \
  --point 0.484 0.609 \
  --op background \
  --scene "by a misty mountain lake at dawn"
```

Output images will look like:

| before | delete | move | bigger | smaller | background |
| :---: | :---: | :---: | :---: | :---: | :---: |
| <img src="assets/elephant.png" width="100%"> | <img src="assets/edit_delete.png" width="100%"> | <img src="assets/edit_move.png" width="100%"> | <img src="assets/edit_bigger.png" width="100%"> | <img src="assets/edit_smaller.png" width="100%"> | <img src="assets/edit_background.png" width="100%"> |

## Zero-Shot Layout Control

To repaint an image onto a painted layout, run the following command:

```bash
python inference.py layout \
  --checkpoint runs/generator_512/ckpt/latest.pt \
  --image assets/mountain.png \
  --caption "A snow-capped mountain behind a green meadow under a clear blue sky." \
  --map assets/mountain_map.png
```

A map is a 32x32 image of class ids, with the classes listed under `seg_classes` in `model_configs/config.json`. Without `--image`, the model's own sample of the caption is repainted instead, saved next to the outputs.

Output images will look like:

| before | map | output |
| :---: | :---: | :---: |
| <img src="assets/mountain.png" width="100%"> | <img src="assets/mountain_map_preview.png" width="100%"> | <img src="assets/layout_result.png" width="100%"> |

## Editing with Fine-Tuning

Prepare two more dataset list files, `data/edit/pairs.jsonl` and `data/layout/labels.jsonl`. Each line should follow these formats:

```json
{"source": "sources/000001.jpg", "image": "targets/000001.jpg", "instruction": "Make it winter with snow covering everything."}
```

```json
{"image": "images/000001.jpg", "caption": "A snow-capped mountain behind a green meadow under a clear blue sky.", "segments": "segments/000001.png", "classes": {"1": "sky-other-merged", "2": "mountain-merged"}}
```

To fine-tune the generator for editing:

```bash
python preflight.py --config configs/s3edit_512.yaml
python train.py --config configs/s3edit_512.yaml
```

To edit an image with an instruction:

```bash
python inference.py s3edit \
  --checkpoint runs/s3edit_512/ckpt/latest.pt \
  --image assets/elephant.png \
  --instruction "Make it winter with snow covering everything."
```

Output images will look like:

| before | "Make it winter with snow covering everything." | "Turn the sky into a starry night with the Milky Way." |
| :---: | :---: | :---: |
| <img src="assets/elephant.png" width="100%"> | <img src="assets/s3edit_winter.png" width="100%"> | <img src="assets/s3edit_starry_night.png" width="100%"> |

The same command runs inpainting, outpainting, layout control, and depth control with `--task`. The caption describes the whole output image:

```bash
# --task can be inpaint or outpaint; the white region of the mask is generated
python inference.py s3edit --task inpaint \
  --checkpoint runs/s3edit_512/ckpt/latest.pt \
  --image photo.png \
  --mask mask.png \
  --caption "A red apple lying on green grass in an orchard."

# layout control from a segment map
python inference.py s3edit --task layout \
  --checkpoint runs/s3edit_512/ckpt/latest.pt \
  --segments segments.png \
  --classes 1=sky-other-merged 2=mountain-merged \
  --caption "A snow-capped mountain behind a green meadow under a clear blue sky."

# depth control from a depth map
python inference.py s3edit --task depth \
  --checkpoint runs/s3edit_512/ckpt/latest.pt \
  --depth depth.png \
  --caption "A snow-capped mountain behind a green meadow under a clear blue sky."
```

A segment map is an image of segment ids, with 0 for no segment, and `--classes` gives the class of each id, as in `data/layout/labels.jsonl`. To give some segments as the pixels of an image instead, add `--image photo.png --pixels 2`. A depth map is a grey image with near in white.

## License

The code is licensed under the [CC-BY-NC 4.0 License](LICENSE).

## Citation

```bibtex
@article{rawal2026sphere,
  title={Sphere Encoders for One-Step Text-to-Image Generation},
  author={Rawal, Ruchit and Jia, Menglin and Yue, Kaiyu and Goldstein, Tom},
  journal={arXiv preprint arXiv:2612.06311},
  year={2026}
}
```
