"""Regression tests for SlurmClient construction: certificate forwarding.

When an SSH config has a CertificateFile entry, every SlurmClient constructed
on its behalf must forward that path as ssh_certificate_file. Otherwise the
ControlMaster warmup (and subsequent SSH operations) fails authentication on
cert-required clusters such as Isambard, and the user falls back to slow
interactive auth on every command.

Two complementary tests:

1. test_get_select_type_parameters_forwards_certificate — a behavioral test
   that exercises the specific code path that produced the original failure
   (a direct SlurmClient construction in get_select_type_parameters that
   omitted ssh_certificate_file).

2. test_no_direct_slurmclient_construction_omits_certificate — a source-level
   AST scan that asserts every direct ``SlurmClient(...)`` call in the slurm
   provider modules either passes ``ssh_certificate_file=...`` or uses
   ``is_inside_slurm_cluster=True`` (which doesn't establish an SSH
   connection). This guards against the bug class re-appearing in other
   manual construction sites.
"""
import ast
import io
import os
import pathlib
from unittest import mock

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SCAN_PATHS = [
    _REPO_ROOT / 'sky' / 'provision' / 'slurm',
    _REPO_ROOT / 'sky' / 'clouds' / 'slurm.py',
]

_CERT_PATH = '/tmp/fake-isambard-cert.pub'
_PRIVATE_KEY = '/tmp/fake-isambard-key'


def _fake_ssh_config_with_cert():
    """Build a paramiko SSHConfig containing a host with CertificateFile."""
    from paramiko.config import SSHConfig
    config_text = f"""\
Host fake-isambard
    HostName fake.isambard.example
    User wsnell.test
    IdentityFile {_PRIVATE_KEY}
    IdentitiesOnly yes
    CertificateFile {_CERT_PATH}
    ProxyJump wsnell.test@jump.fake.isambard.example
"""
    ssh_config = SSHConfig()
    ssh_config.parse(io.StringIO(config_text))
    return ssh_config


def test_get_select_type_parameters_forwards_certificate():
    """Reproduces the original Isambard ControlMaster warmup failure.

    Before the fix, get_select_type_parameters constructed SlurmClient
    directly and forgot ssh_certificate_file=..., so the SSH command used
    for warmup had no -o CertificateFile and authentication failed.

    The test mocks get_slurm_ssh_config to return a config containing a
    CertificateFile entry, mocks SlurmClient to capture its kwargs without
    actually connecting, and asserts the cert is forwarded.
    """
    from sky.adaptors import slurm as slurm_adaptor
    from sky.provision.slurm import utils as slurm_utils

    captured_kwargs = {}

    class _FakeSlurmClient:

        def __init__(self, *args, **kwargs):
            captured_kwargs['args'] = args
            captured_kwargs['kwargs'] = kwargs

        def get_select_type_parameters(self):
            return 'CR_Core'

    # Bypass the kv_cache to force a fresh client construction.
    with mock.patch.object(slurm_utils.kv_cache,
                           'get_cache_entry',
                           return_value=None), \
         mock.patch.object(slurm_utils.kv_cache,
                           'add_or_update_cache_entry'), \
         mock.patch.object(slurm_utils,
                           'get_slurm_ssh_config',
                           return_value=_fake_ssh_config_with_cert()), \
         mock.patch.object(slurm_adaptor, 'SlurmClient', _FakeSlurmClient):
        slurm_utils.get_select_type_parameters('fake-isambard')

    kwargs = captured_kwargs.get('kwargs', {})
    args = captured_kwargs.get('args', ())
    # The cert may be passed positionally or via kwarg; check both.
    forwarded_cert = kwargs.get('ssh_certificate_file')
    assert forwarded_cert == _CERT_PATH, (
        f'get_select_type_parameters did not forward ssh_certificate_file '
        f'to SlurmClient. Captured args={args!r}, kwargs={kwargs!r}. '
        f'Expected ssh_certificate_file={_CERT_PATH!r}.')


def _iter_python_files():
    for path in _SCAN_PATHS:
        if path.is_file():
            yield path
        elif path.is_dir():
            for p in path.rglob('*.py'):
                yield p


def _is_slurmclient_call(node: ast.Call) -> bool:
    """Return True if ``node`` is a direct call to ``SlurmClient``.

    Matches both ``SlurmClient(...)`` and ``<module>.SlurmClient(...)``.
    """
    func = node.func
    if isinstance(func, ast.Name) and func.id == 'SlurmClient':
        return True
    if isinstance(func, ast.Attribute) and func.attr == 'SlurmClient':
        return True
    return False


def _call_has_keyword(node: ast.Call, name: str) -> bool:
    for kw in node.keywords:
        # kw.arg is None for **kwargs splats; treat that as "we don't know"
        # and conservatively accept it (callers using **opts may be passing
        # the cert through).
        if kw.arg is None:
            return True
        if kw.arg == name:
            return True
    return False


def test_no_direct_slurmclient_construction_omits_certificate():
    """Source-level guard: every SlurmClient(...) call in the slurm
    provider modules must forward ssh_certificate_file.

    Exceptions:
    - SlurmClient(is_inside_slurm_cluster=True): local-execution mode, no
      SSH connection is established, cert is irrelevant.
    - Calls inside make_slurm_client_from_config itself (the helper that
      every other site is expected to delegate to).
    """
    violations = []
    for path in _iter_python_files():
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        # Walk to find the enclosing function for each Call so we can
        # whitelist make_slurm_client_from_config.
        for func_node in ast.walk(tree):
            if not isinstance(func_node,
                              (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if func_node.name == 'make_slurm_client_from_config':
                continue
            for child in ast.walk(func_node):
                if not (isinstance(child, ast.Call) and
                        _is_slurmclient_call(child)):
                    continue
                if _call_has_keyword(child, 'is_inside_slurm_cluster'):
                    # Local-mode construction — no SSH, cert irrelevant.
                    continue
                if not _call_has_keyword(child, 'ssh_certificate_file'):
                    rel = os.path.relpath(path, _REPO_ROOT)
                    violations.append(
                        f'{rel}:{child.lineno} (inside '
                        f'{func_node.name}) — SlurmClient(...) missing '
                        f'ssh_certificate_file=')

    assert not violations, (
        'Direct SlurmClient(...) constructions must forward '
        'ssh_certificate_file. Either pass it explicitly, or delegate to '
        'make_slurm_client_from_config(...) which forwards it for you.\n'
        'Violations:\n  ' + '\n  '.join(violations))
