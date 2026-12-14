"""Managed llama profile agreement at registry load, without runtime activity."""
from pathlib import Path
import pytest
import yaml
from lnab.providers.registry import Registry


@pytest.mark.parametrize("flag,value", [("--ctx-size", "16384"), ("--cache-type-k", "f16"),
                                        ("--cache-type-v", "f16")])
def test_managed_llama_profile_agrees(flag, value):
    root = Path(__file__).resolve().parents[1]
    data = yaml.safe_load((root/"config/models.yaml").read_text())
    args = data["services"]["llama-27b"]["launch"]["argv"]
    args[args.index(flag)+1] = value
    with pytest.raises(ValueError, match="must equal model profile"):
        Registry.model_validate(data)
