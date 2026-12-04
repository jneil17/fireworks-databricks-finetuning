"""Release hygiene: one version everywhere, and the leak scan catches what it should."""
import json
import os
import re
import shutil
import subprocess

import pytest

import fwdbx
from conftest import ROOT


def _changelog_version():
    with open(os.path.join(ROOT, "CHANGELOG.md")) as f:
        m = re.search(r"^## \[?(\d+\.\d+\.\d+)\]?", f.read(), re.M)
    assert m, "CHANGELOG.md has no version heading"
    return m.group(1)


def test_versions_match_the_changelog():
    v = _changelog_version()
    assert fwdbx.UA_VERSION == v and fwdbx.USER_AGENT == f"fireworks_finetuning-loop/{v}"
    with open(os.path.join(ROOT, "app", "backend", "settings.py")) as f:  # no fastapi needed for this check
        assert f'APP_VERSION = "{v}"' in f.read()
    with open(os.path.join(ROOT, "app", "package.json")) as f:
        assert json.load(f)["version"] == v


SCAN = os.path.join(ROOT, "scripts", "scan_public.sh")


def _scan(path):
    return subprocess.run(["bash", SCAN, str(path)], capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_scan_passes_a_clean_tree(tmp_path):
    (tmp_path / "README.md").write_text("Contact sales@fireworks.ai. Use <catalog>.<schema> and run <run_id>.\n")
    r = _scan(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr


# Leak-shaped strings are assembled at run time so this file doesn't trip the scan itself.
LEAKS = {
    "run or job id": "run " + "48429122" + "0026854",
    "workspace host": "https://" + "dbc-" + "0a1b2c3d-ffff" + ".cloud.databricks" + ".com",
    "personal path": "/" + "Users/" + "someone/code",
    "email": "someone" + "@" + "corp.example" + "co.io",
    "Fireworks key shape": "fw_" + "A1b2C3d4E5f6G7h8I9j0K1",
    "sk- key shape": "sk-" + "abcdefghijklmnopqrstuvwx",
}


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("rule", sorted(LEAKS))
def test_scan_catches(tmp_path, rule):
    (tmp_path / "notes.md").write_text(f"text {LEAKS[rule]} text\n")
    r = _scan(tmp_path)
    assert r.returncode == 1 and r.stdout.startswith(rule), r.stdout + r.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_scan_extra_pattern(tmp_path):
    (tmp_path / "a.txt").write_text("catalog acme_prod\n")
    r = subprocess.run(["bash", SCAN, str(tmp_path), "--extra", "real catalog=acme_prod"], capture_output=True, text=True)
    assert r.returncode == 1 and "real catalog: a.txt:1:" in r.stdout
