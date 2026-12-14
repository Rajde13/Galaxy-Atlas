"""Every source file must reach GitHub: Kaggle and Colab run the code from a fresh clone."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("git") or not (ROOT / ".git").exists(), reason="no git")
def test_no_source_file_is_git_ignored():
    ignored = subprocess.run(
        [
            "git",
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "galaxy_atlas",
            "configs",
            "notebooks",
            "tests",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    source = [f for f in ignored if f.endswith((".py", ".yaml", ".ipynb", ".toml", ".md"))]
    assert not source, f"git ignores these source files: {source}"


def test_gpu_is_hidden_from_the_real_process_environment():
    """conftest hides the laptop GPU. Checked in a child process, which sees the real OS
    environment: on Windows an empty value would silently delete the variable."""
    import sys

    code = "import os; print(os.environ.get('CUDA_VISIBLE_DEVICES'))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "-1"
