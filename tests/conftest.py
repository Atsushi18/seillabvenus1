"""Shared pytest fixtures and heavy-dependency stubs.

The source modules (``pytorch/src/soccer_tracker.py`` and
``pytorch/src/tracking.py``) import large, GPU-oriented libraries
(``cv2``, ``torch``, ``torchvision``, ``ultralytics``) at module import
time. Those packages are neither installed nor usable in a plain CI
environment, so we replace them with lightweight ``MagicMock`` stand-ins
before importing the modules under test. Only pure-Python / NumPy /
scikit-learn logic is exercised by the tests, none of which needs the
real heavy dependencies.
"""

import importlib.util
import os
import sys
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTORCH_SRC = os.path.join(REPO_ROOT, "pytorch", "src")

# Heavy modules that must be stubbed so the source files can be imported.
_STUBBED_MODULES = (
    "cv2",
    "torch",
    "torchvision",
    "torchvision.transforms",
    "torchvision.models",
    "ultralytics",
)


def _install_stubs():
    for name in _STUBBED_MODULES:
        sys.modules.setdefault(name, mock.MagicMock())


def _load_module(module_name, relative_path):
    """Load a source file as a module without executing it as ``__main__``."""
    _install_stubs()
    path = os.path.join(REPO_ROOT, relative_path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Install stubs eagerly so any import performed at collection time succeeds.
_install_stubs()
