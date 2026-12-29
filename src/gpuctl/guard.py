"""Refuse privilege-escalation commands before they ever reach the remote host."""

from __future__ import annotations

import os
import re
from typing import Sequence

PRIVILEGE_TOKENS = frozenset({"sudo", "su", "doas", "pkexec"})
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+")


def contains_privilege_command(argv: Sequence[str]) -> bool:
    """Return True if any word (or quoted inner word) names a privilege tool.

    Errs on the side of rejection: the command is split into word-like tokens
    across every argument, including inside quotes such as ``bash -c 'sudo id'``.
    """
    for arg in argv:
        for token in _TOKEN_RE.findall(str(arg)):
            if os.path.basename(token).lower() in PRIVILEGE_TOKENS:
                return True
    return False
