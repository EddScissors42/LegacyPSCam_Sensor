"""
Names of the Windows shared-memory channels as they are actually opened.

The channel constants (`Local\\LegacyWebcamKinect*`, `Local\\LegacyPSMoveState`) are the binary contract with
`tools/Legacy20*.dll` and `tools/LegacyMove*.dll`, which have them compiled in. In normal use they are opened
unchanged. When `LEGACYPSCAM_IPC_NAMESPACE` is set (the test suite does this), every channel gets that suffix,
so tests never write into the channels of a running app or game.
"""
from __future__ import annotations

import os

IPC_NAMESPACE_ENV = "LEGACYPSCAM_IPC_NAMESPACE"


def ipc_namespace() -> str:
    """The active test namespace, or "" in normal use."""
    return os.environ.get(IPC_NAMESPACE_ENV, "").strip()


def ipc_name(name: str) -> str:
    """The name to open for a channel: unchanged in normal use, suffixed under a test namespace."""
    ns = ipc_namespace()
    return f"{name}_{ns}" if ns else name
