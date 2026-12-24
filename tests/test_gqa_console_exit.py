import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import gqa_benchmark
import gqa_convert_cli
from engine.checkpoint import save_checkpoint
from nn import GPT

ROOT = Path(__file__).resolve().parents[1]
BENCH_ARGS = ["--vocab", "16", "--ctx", "8", "--d", "8", "--heads", "2", "--kv-heads", "1", "2",
              "--layers", "1", "--warmup", "0", "--repeats", "1", "--json"]


def _checkpoint(path):
    model = GPT(vocab_size=16, context_len=4, d_model=8, num_heads=4, d_ff=16, num_layers=1, dropout=0.0)
    save_checkpoint(path, model, metadata={"model_config": model.config()})


@pytest.mark.parametrize("script,target", [
    ("tiny-gqa-convert", "gqa_convert_cli:console_main"),
    ("tiny-gqa-benchmark", "gqa_benchmark:console_main"),
])
def test_console_scripts_point_at_integer_entry_points(script, target):
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r"^%s\s*=\s*\"([^\"]+)\"" % re.escape(script), text, re.MULTILINE)
    assert match is not None and match.group(1) == target


def test_convert_console_main_exits_zero_without_stderr(tmp_path, capsys):
    source, destination = tmp_path / "source.pkl", tmp_path / "out.npz"
    _checkpoint(source)
    with pytest.raises(SystemExit) as exc:
        sys.exit(gqa_convert_cli.console_main([str(source), str(destination), "--kv-heads", "2", "--json"]))
    assert exc.value.code == 0
    assert capsys.readouterr().err == ""
    assert destination.exists()


def test_benchmark_console_main_exits_zero_without_stderr(capsys):
    with pytest.raises(SystemExit) as exc:
        sys.exit(gqa_benchmark.console_main(BENCH_ARGS))
    assert exc.value.code == 0
    assert capsys.readouterr().err == ""


def test_main_still_returns_report_for_in_process_callers(tmp_path):
    source = tmp_path / "source.pkl"
    _checkpoint(source)
    report = gqa_convert_cli.main([str(source), str(tmp_path / "copy.pkl"), "--kv-heads", "1"])
    assert isinstance(report, dict) and report["kv_heads"] == 1


@pytest.mark.parametrize("command", ["tiny-gqa-convert", "tiny-gqa-benchmark"])
def test_installed_console_script_success_exit_status(command, tmp_path):
    executable = shutil.which(command)
    assert executable is not None, f"installed console script {command!r} was not found"
    if command == "tiny-gqa-convert":
        source = tmp_path / "source.pkl"
        _checkpoint(source)
        args = [str(source), str(tmp_path / "out.npz"), "--kv-heads", "2", "--json"]
    else:
        args = BENCH_ARGS
    completed = subprocess.run([executable, *args], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
