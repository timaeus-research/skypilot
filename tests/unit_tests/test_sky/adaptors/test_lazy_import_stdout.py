"""Regression: LazyImport must survive a closed sys.stdout at import time.

A long-lived controller process can end up with ``sys.stdout`` pointing at a
*closed* stream (e.g. a ``RedirectOutputForProcess`` block that closed its file
without restoring ``sys.stdout``, or a closed context log handle). The RunPod
SDK import chain calls ``sys.stdout.isatty()`` at import time (via
``tqdm_loggable``), which then raises ``ValueError: I/O operation on closed
file``. Because :class:`sky.adaptors.common.LazyImport` only catches
``ImportError``, that error propagates and ``self._module`` stays ``None`` --
so every later call re-attempts (and re-fails) the import, permanently
poisoning the process for that cloud.

These tests reproduce the failure against the REAL ``LazyImport`` (no mock or
reimplementation of SkyPilot code). They FAIL until ``LazyImport`` is hardened
to tolerate a broken stdout during the import.
"""
import os
import sys

import pytest

from sky.adaptors import common


def _closed_stream():
    """A real, closed file object: isatty()/write() raise the I/O error."""
    stream = open(os.devnull, 'w', encoding='utf-8')
    stream.close()
    return stream


def test_lazy_import_survives_closed_stdout(tmp_path, monkeypatch):
    """Real LazyImport importing a module that queries stdout at import time.

    Deterministic reproduction with no third-party cloud SDK required: a tiny
    module whose body calls ``sys.stdout.isatty()`` -- exactly what the RunPod
    chain (tqdm_loggable) does at import time.
    """
    mod_name = 'sky_test_isatty_at_import'
    (tmp_path / f'{mod_name}.py').write_text(
        'import sys\n'
        '# Mirrors tqdm_loggable/utils.py: queries the stream at import time.\n'
        'sys.stdout.isatty()\n',
        encoding='utf-8')
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(mod_name, None)

    lazy = common.LazyImport(mod_name)

    saved = sys.stdout
    sys.stdout = _closed_stream()
    try:
        # Desired behavior: the import tolerates a closed stdout. Pre-fix this
        # raises ``ValueError: I/O operation on closed file``.
        lazy.load_module()
    finally:
        sys.stdout = saved
        sys.modules.pop(mod_name, None)


def test_lazy_import_survives_closed_stdout_runpod():
    """Exact reproduction via the REAL runpod import chain.

    Skipped where the runpod extra isn't installed.
    """
    pytest.importorskip('runpod')
    pytest.importorskip('tqdm_loggable')

    def _clear_runpod_chain():
        # Force a genuine re-import so tqdm_loggable's import-time isatty()
        # re-runs (rather than returning the already-cached module).
        for mod in list(sys.modules):
            if (mod == 'runpod' or mod.startswith('runpod.') or
                    mod == 'tqdm_loggable' or mod.startswith('tqdm_loggable.')):
                sys.modules.pop(mod, None)

    _clear_runpod_chain()
    lazy = common.LazyImport('runpod')

    saved = sys.stdout
    sys.stdout = _closed_stream()
    try:
        lazy.load_module()
    finally:
        sys.stdout = saved
        _clear_runpod_chain()
