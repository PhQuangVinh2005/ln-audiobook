from pathlib import Path

import pytest

from lnab.services import hardware
from lnab.services.measurement import configured_profile, full_budget_schema
from lnab.providers.registry import load_registry


def fake_process(monkeypatch, executable):
    monkeypatch.setattr(Path, "resolve", lambda self, **kwargs: Path(executable))
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"process\0--type=gpu-process\0")


@pytest.mark.parametrize("executable", ["/opt/google/chrome/chrome", "/usr/bin/gnome-shell",
    "/usr/libexec/gnome-remote-desktop-daemon", "/usr/bin/ptyxis", "/usr/bin/nautilus"])
def test_desktop_has_no_fixed_memory_ceiling(monkeypatch, executable):
    fake_process(monkeypatch, executable)
    assert hardware.admit_desktop({"gpus": [{"used_mib": 5000}], "compute_processes": "123, 4000"})


@pytest.mark.parametrize("executable", ["/usr/bin/python3", "/opt/strata/strata",
    "/usr/bin/ollama", "/home/user/llama-server", "/home/user/vllm"])
def test_unknown_compute_always_blocks(monkeypatch, executable):
    fake_process(monkeypatch, executable)
    with pytest.raises(RuntimeError, match="Non-desktop"):
        hardware.admit_desktop({"gpus": [{"used_mib": 1}], "compute_processes": "123, 1"})


def test_known_discord_desktop_is_not_misclassified_as_inference(monkeypatch):
    fake_process(monkeypatch, str(Path.home()/".config/discord/app-1.0.172/Discord"))
    assert hardware.admit_desktop({"gpus": [{"used_mib": 2000}], "compute_processes": "123, 69"})
    fake_process(monkeypatch, str(Path.home()/".config/strata/app-1.0.172/Strata"))
    with pytest.raises(RuntimeError, match="Non-desktop"):
        hardware.admit_desktop({"gpus": [{"used_mib": 2000}], "compute_processes": "123, 69"})


def test_profile_copy_does_not_mutate_legacy_or_registry():
    root = Path(__file__).resolve().parents[1]
    original = load_registry(root/"config/models.yaml")
    before = original.model_dump()
    selected, model, spec = configured_profile(original, "qwen38-27b-q3", 24576)
    assert original.model_dump() == before
    assert model.context_size == 24576 and model.max_output == 7168
    assert spec.launch.argv[spec.launch.argv.index("--ctx-size") + 1] == "24576"
    assert model.runtime_profile().cache_k == model.runtime_profile().cache_v == "q8_0"
    assert selected.entry("qwen-local") == original.entry("qwen-local")


def test_full_budget_fixture_uses_few_long_items_not_7168_repetitions():
    array = full_budget_schema()["properties"]["lines"]
    assert array["minItems"] == array["maxItems"] == 64
    assert array["minItems"] < 2000
    assert array["items"]["enum"][0].count("Hôm nay trời đẹp.") == 32
