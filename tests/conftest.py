import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest  # noqa: E402


@pytest.fixture
def project_root():
    return ROOT


@pytest.fixture
def cfg(project_root):
    from vfm.config import load_config

    return load_config(project_root / "config.yaml", root=project_root)
