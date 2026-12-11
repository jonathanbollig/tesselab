"""A new module from the scaffold and the built-in modules with a sample pass tesselab check."""
import os
import shutil

import pytest

from tesselab.check import check_module

BUILTIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "tesselab", "builtin_modules")


def test_new_module_passes_check(tmp_path):
    from tesselab.scaffold import new_module
    folder = new_module(str(tmp_path / "curve_tool"))
    report = check_module(folder, pictures=False)
    assert report.passed, report.text()
    assert not [m for level, m in report.entries if level == "warning"], report.text()


@pytest.mark.parametrize("name", ["transient_absorption", "uv_photochemistry"])
def test_modules_with_a_sample_pass_check(name, tmp_path):
    folder = tmp_path / name
    shutil.copytree(os.path.join(BUILTIN, name), folder, ignore=shutil.ignore_patterns("check", "__pycache__"))
    report = check_module(str(folder), pictures=False)
    assert report.passed, report.text()
