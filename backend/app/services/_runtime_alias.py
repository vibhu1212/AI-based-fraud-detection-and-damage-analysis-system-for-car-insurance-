"""Load canonical module implementations behind Windows-safe backend paths.

Git symlinks are checked out as plain text on Windows when symlink support is
disabled. The small service adapters call this helper so Python imports the
canonical source under ``modules/`` on every platform.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def alias_module(canonical_name: str, public_name: str) -> ModuleType:
    """Expose the canonical module object under an ``app.services`` name."""
    module = importlib.import_module(canonical_name)
    sys.modules[public_name] = module
    return module
