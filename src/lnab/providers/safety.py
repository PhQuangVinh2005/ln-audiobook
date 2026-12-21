"""Durable upper-bound reservations. An uncertain paid request stays reserved."""
from decimal import Decimal
import json

from lnab.storage import atomic_write, data_hash, json_text, validate_id
from lnab.secrets import SecretStore


def provider_key(root, name, *, store=None):
    """Fresh lookup on every request: rotating a key never requires a restart."""
    key = (store if store is not None else SecretStore(root / "config/local.secrets.yaml")).get_secret(name)
    if key and (not key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in key)):
        raise ValueError("Invalid provider credential; value withheld")
    return key


class ProviderApprovalRequired(RuntimeError):
    pass


class CostCapExceeded(RuntimeError):
    pass


def consent_key(model):
    return data_hash({"provider": model.provider, "base_url": model.base_url,
                      "data_policy": model.data_policy})


def authorize(path, model):
    if model.provider in {"llamacpp", "local_openai"}:
        raise ValueError("Local models need no paid-provider approval")
    data = json.loads(path.read_text()) if path.exists() else {}
    data[consent_key(model)] = {"provider": model.provider, "data_policy": model.data_policy,
                                "explicit_user_consent": True}
    atomic_write(path, json_text(data))


def require_consent(path, model):
    data = json.loads(path.read_text()) if path.exists() else {}
    if not data.get(consent_key(model), {}).get("explicit_user_consent"):
        raise ProviderApprovalRequired(
            f"Ask the user before the first paid {model.provider} call or changed data policy. "
            "No request was sent.")


class CostLedger:
    """Used under application library_lock; process interruption cannot reset spend."""
    def __init__(self, work, run_id, cap):
        validate_id(run_id)
        self.path = work / "model-costs" / f"{run_id}.json"
        self.cap = Decimal(str(cap))
        if not self.cap.is_finite() or self.cap <= 0:
            raise ValueError("Paid inference requires a finite positive per-run cap")
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"calls": {}, "cap": str(self.cap)}
        if "cap" not in self.data or Decimal(self.data["cap"]) != self.cap:
            raise CostCapExceeded("Run cap differs from durable ledger; explicit reconciliation required")

    def reserve(self, call_id, upper_bound, *, fallback=False, fallback_cap=None):
        if self.data.get("blocked"):
            raise CostCapExceeded("Run blocked by inconsistent provider usage; reconcile before resuming")
        upper_bound = Decimal(str(upper_bound))
        if not upper_bound.is_finite() or upper_bound < 0:
            raise ValueError("Invalid cost reservation")
        if call_id in self.data["calls"]:
            raise CostCapExceeded("Paid call already charged or uncertain; retained for reconciliation")
        total = sum(Decimal(c["amount"]) for c in self.data["calls"].values())
        if total + upper_bound > self.cap:
            raise CostCapExceeded("Run cost cap reached before sending request; resume with same run ID")
        if fallback:
            spent = sum(Decimal(c["amount"]) for c in self.data["calls"].values() if c["fallback"])
            if fallback_cap is None or spent + upper_bound > Decimal(str(fallback_cap)):
                raise CostCapExceeded("Fallback cost cap reached before request")
        self.data["calls"][call_id] = {"amount": str(upper_bound), "status": "reserved",
                                       "fallback": fallback}
        self.save()

    def settle(self, call_id, actual):
        actual = Decimal(str(actual))
        entry = self.data["calls"][call_id]
        if not actual.is_finite() or actual < 0 or actual > Decimal(entry["amount"]):
            self.data["blocked"] = True
            self.save()
            raise CostCapExceeded("Provider usage exceeded conservative reservation; stop and reconcile")
        entry.update(amount=str(actual), status="settled")
        self.save()

    def save(self):
        atomic_write(self.path, json_text(self.data))
