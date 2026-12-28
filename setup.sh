#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -e
cd "$(dirname "$0")"

conda create -y -n s3 python=3.12
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate s3
pip install -r requirements.txt
