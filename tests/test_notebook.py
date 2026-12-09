"""The notebook's setup cell picks the right platform (Kaggle also ships google.colab)."""

import json
import sys
import types
from pathlib import Path

import pytest

CELL = "".join(
    json.loads(Path("notebooks/run.ipynb").read_text(encoding="utf-8"))["cells"][2]["source"]
)


@pytest.mark.parametrize(
    "env,mounted,platform",
    [
        ({"KAGGLE_KERNEL_RUN_TYPE": "Batch", "COLAB_RELEASE_TAG": ""}, False, "kaggle"),
        ({"KAGGLE_KERNEL_RUN_TYPE": "", "COLAB_RELEASE_TAG": "release-colab"}, True, "colab"),
        ({"KAGGLE_KERNEL_RUN_TYPE": "", "COLAB_RELEASE_TAG": ""}, False, "local"),
    ],
)
def test_drive_is_mounted_only_on_colab(monkeypatch, capsys, env, mounted, platform):
    calls = []
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda path: calls.append(path))
    colab.userdata = types.SimpleNamespace(get=lambda name: None)
    google = types.ModuleType("google")
    google.colab = colab
    # google.colab importable everywhere, as on Kaggle
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr("os.path.exists", lambda p: False)
    exec(CELL, {})
    assert bool(calls) == mounted
    assert f"platform: {platform}" in capsys.readouterr().out
