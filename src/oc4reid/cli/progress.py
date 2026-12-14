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
"""Progress to stderr.

A text bar when stderr is a terminal, periodic lines when it is not, so ``--json`` on stdout stays
parseable and a log stays readable. The reporting belongs to the interface; a stage reports into
this sink and never learns whether anything is drawn.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field


@dataclass
class Progress:
    stream: object = field(default_factory=lambda: sys.stderr)
    every: float = 2.0  # seconds between lines when not a terminal
    phase: str = ""
    total: int = 0
    n: int = 0
    _last: float = 0.0
    _tty: bool = False

    def __post_init__(self) -> None:
        self._tty = bool(getattr(self.stream, "isatty", lambda: False)())

    def start(self, phase: str, total: int) -> None:
        self.phase, self.total, self.n, self._last = phase, total, 0, 0.0
        self._emit("", force=True)

    def step(self, item: str = "") -> None:
        self.n += 1
        self._emit(item)

    def done(self) -> None:
        self._emit("", force=True)
        if self._tty:
            print(file=self.stream)

    def _emit(self, item: str, force: bool = False) -> None:
        now = time.monotonic()
        if not force and not self._tty and now - self._last < self.every:
            return
        self._last = now
        if self.total:
            frac = self.n / self.total
            bar = "#" * int(30 * frac) + "-" * (30 - int(30 * frac))
            text = f"[{bar}] {self.n}/{self.total} {self.phase} {item}"
        else:
            text = f"{self.phase} {self.n} {item}"
        if self._tty:
            print("\r" + text[:120].ljust(120), end="", file=self.stream, flush=True)
        else:
            print(text, file=self.stream, flush=True)

    def say(self, msg: str) -> None:
        if self._tty:
            print("\r" + " " * 120 + "\r", end="", file=self.stream)
        print(msg, file=self.stream, flush=True)
