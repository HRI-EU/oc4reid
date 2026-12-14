#!/usr/bin/env bash
#
#  BSD 3-Clause License
#
#  Copyright (c) 2025, Honda Research Institute Europe GmbH
#  All rights reserved.
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#  3. Neither the name of the copyright holder nor the names of its
#     contributors may be used to endorse or promote products derived from
#     this software without specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
#  SPDX-License-Identifier: BSD-3-Clause
#
# 2. Download the models and the benchmarks, then extract the per-frame descriptors.
#    scripts/download.sh                          models, Market-1501, descriptors
#    scripts/download.sh --no-models              benchmarks only
# Only Market-1501 is downloaded. MARS and DukeMTMC-VideoReID are placed by hand (README,
# section Download); the command checks them and says where they go. Extraction covers every
# benchmark whose images are in place and wants a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
status=0
nice -n 10 uv run oc4reid download "$@" || status=$?
if [[ $status -ne 0 && $status -ne 1 ]]; then exit "$status"; fi  # 1: a benchmark to place by hand
args=()
while [[ $# -gt 0 ]]; do  # extraction takes the shared options only
  case "$1" in --no-models|--no_models) shift ;; *) args+=("$1"); shift ;; esac
done
nice -n 10 uv run oc4reid extract "${args[@]}"
