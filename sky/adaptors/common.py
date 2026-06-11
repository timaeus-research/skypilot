"""Lazy import for modules to avoid import error when not used."""
import contextlib
from importlib import util as importlib_util
import functools
import importlib
import os
import sys
import threading
import types
from typing import Any, Callable, List, Optional, Tuple


def _stream_is_broken(stream: Optional[Any]) -> bool:
    """Whether a stdio stream is unusable for an import that may query it.

    Some third-party modules touch ``sys.stdout`` at import time -- e.g. the
    RunPod SDK pulls in ``tqdm_loggable``, which calls ``sys.stdout.isatty()``
    at module level. In a long-lived controller process whose ``sys.stdout``
    was pointed at a file that has since been closed, that call raises
    ``ValueError: I/O operation on closed file`` and aborts the import.
    """
    if stream is None:
        return True
    try:
        stream.isatty()
    except Exception:  # pylint: disable=broad-except
        # ValueError (closed file), OSError, or anything else means the stream
        # cannot be safely queried during an import.
        return True
    return bool(getattr(stream, 'closed', False))


@contextlib.contextmanager
def _safe_import_streams():
    """Point sys.stdout/stderr at a guaranteed-open stream during an import.

    This is a no-op unless the current stream is actually broken, so the
    common (healthy) case is byte-for-byte untouched. When a substitute is
    needed we use a fresh dup of the process's real fd 1 (falling back to
    ``os.devnull``) -- an independent OS handle that stays valid even if a
    module were to capture it, and ``closefd=True`` guarantees closing our
    wrapper never closes fd 1 itself. The original streams are always restored.
    """
    saved_stdout, saved_stderr = sys.stdout, sys.stderr
    safe = None
    try:
        if _stream_is_broken(sys.stdout) or _stream_is_broken(sys.stderr):
            try:
                safe = os.fdopen(os.dup(1), 'w', closefd=True)
            except OSError:
                safe = open(os.devnull, 'w', encoding='utf-8')
            if _stream_is_broken(sys.stdout):
                sys.stdout = safe
            if _stream_is_broken(sys.stderr):
                sys.stderr = safe
        yield
    finally:
        sys.stdout, sys.stderr = saved_stdout, saved_stderr
        if safe is not None:
            try:
                safe.close()
            except Exception:  # pylint: disable=broad-except
                pass


class LazyImport(types.ModuleType):
    """Lazy importer for modules.

    This is mainly used in two cases:
    1. Heavy 3rd party modules: They can be time-consuming to import
    and not necessary for all `sky` imports, e.g., numpy(700+ms),
    pendulum(500+ms), cryptography(500+ms), pandas(200+ms), and
    networkx(100+ms), etc. With this class, we can avoid the
    unnecessary import time when the module is not used (e.g.,
    `networkx` should not be imported for `sky status` and `pandas`
    should not be imported for `sky exec`).

    2. Cloud modules in cloud adaptors: cloud dependencies are only required
    when a cloud is enabled, so we only import them when actually needed.
    """

    def __init__(self,
                 module_name: str,
                 import_error_message: Optional[str] = None,
                 set_loggers: Optional[Callable] = None):
        self._module_name = module_name
        self._module: Optional[types.ModuleType] = None
        self._import_error_message = import_error_message
        self._set_loggers = set_loggers
        self._lock = threading.RLock()

    def load_module(self):
        # Avoid extra imports when multiple threads try to import the same
        # module. The overhead is minor since import can only run in serial
        # due to GIL even in multi-threaded environments.
        with self._lock:
            if self._module is None:
                try:
                    # Guard against a closed sys.stdout/stderr: some modules
                    # query the stream at import time (e.g. the RunPod SDK via
                    # tqdm_loggable). Without this, a closed stream would raise
                    # ValueError (not ImportError), escape the handler below,
                    # leave self._module = None, and poison every later call.
                    # See tests/.../adaptors/test_lazy_import_stdout.py.
                    with _safe_import_streams():
                        self._module = importlib.import_module(
                            self._module_name)
                        if self._set_loggers is not None:
                            self._set_loggers()
                except ImportError as e:
                    if self._import_error_message is not None:
                        raise ImportError(self._import_error_message) from e
                    raise
        return self._module

    def __getattr__(self, name: str) -> Any:
        # Attempt to access the attribute, if it fails, assume it's a submodule
        # and lazily import it
        try:
            if name in self.__dict__:
                return self.__dict__[name]
            return getattr(self.load_module(), name)
        except AttributeError:
            # Dynamically create a new LazyImport instance for the submodule
            submodule_name = f'{self._module_name}.{name}'
            lazy_submodule = LazyImport(submodule_name,
                                        self._import_error_message)
            setattr(self, name, lazy_submodule)
            return lazy_submodule


def load_lazy_modules(modules: Tuple[LazyImport, ...]):
    """Load lazy modules before entering a function to error out quickly."""

    def decorator(func):

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for m in modules:
                m.load_module()
            return func(*args, **kwargs)

        return wrapper

    return decorator


def can_import_modules(module_names: List[str]) -> bool:
    """ module availability without actually importing it to
    save memory footprint.

    Args:
        module_names: List[str], the names of the modules to check.

    Returns:
        True if all modules are available, False otherwise.
        If a module exists in sys.modules, but is set to None,
        then it is considered as not available.
    """
    try:
        for module_name in module_names:
            module_spec = importlib_util.find_spec(module_name)
            if module_spec is None:
                return False
        return True
    except ValueError:
        return False
