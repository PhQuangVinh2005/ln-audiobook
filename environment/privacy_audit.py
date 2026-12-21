"""Read-only public-tree audit. Emits paths/reasons, never matched private text.

Exact phrase matching supplements, but does not replace, human diff review.
Run from the repository root; --staged checks exact index bytes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess


def windows(text, size=12):
    words = re.findall(r"\w+", text.casefold())
    return {hashlib.sha256(" ".join(words[i:i + size]).encode()).digest()
            for i in range(len(words) - size + 1)}


def private_phrases(book):
    phrases = set()
    if book is None:
        return phrases
    for path in (book / "segments").glob("ch*.json"):
        for segment in json.loads(path.read_text())["segments"]:
            for key in ("text_en", "text_vi"):
                phrases.update(windows(segment.get(key, "")))
    return phrases


def inspect(name, payload, phrases):
    path = Path(name)
    if path.parent == Path("config") and path.match("local*.yaml"):
        return "private local configuration must never be tracked"
    private_dirs = {"work", "voices", "models", "runtime", ".cache", "__pycache__"}
    forbidden_suffixes = {".pdf", ".epub", ".wav", ".mp3", ".m4b", ".srt", ".vtt", ".gguf", ".safetensors",
                          ".sqlite", ".db", ".pyc", ".png", ".jpg"}
    if private_dirs.intersection(path.parts) or path.suffix.lower() in forbidden_suffixes:
        return "private path or binary asset"
    if len(payload) > 1024**2:
        return "unexpected file over 1 MiB"
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return "unexpected non-UTF8 payload"
    # High-confidence literal credential formats; code interpolation/placeholders
    # and short synthetic test values are deliberately not credential-shaped.
    patterns = [
        r"\b(?:sk-(?:proj-|ant-)?|hf_|ghp_|github_pat_)[A-Za-z0-9_-]{24,}",
        r"\bAKIA[A-Z0-9]{16}\b",
        r"(?i)\bBearer[ \t]+[A-Za-z0-9_.+/=-]{20,}",
        r"""(?i)(?:api[_-]?key|access[_-]?token|secret[_-]?key)\s*[:=]\s*["'][A-Za-z0-9_.+/=-]{24,}["']""",
        r"(?im)^\s*(?:export\s+)?(?:[A-Z][A-Z0-9_]*_)?(?:API_KEY|ACCESS_TOKEN|SECRET_KEY)"
        r"\s*[:=]\s*[A-Za-z0-9_.+/=-]{24,}\s*(?:#.*)?$",
    ]
    if any(re.search(pattern, text) for pattern in patterns):
        return "possible literal API credential (value redacted)"
    # Public conda build provenance and explicitly synthetic /home/user fixtures
    # are not a developer's home directory. Do not rewrite historical version locks.
    paths = text.replace("/home/conda/feedstock_root/", "").replace("/home/user/", "")
    if re.search(r"/(?:home|Users)/[A-Za-z0-9_.-]+/", paths):
        return "absolute user-home path"
    if phrases.intersection(windows(text)):
        return "private book phrase overlap (12 normalized words)"
    return None


def audit(root, *, staged=False, book=None):
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached"], cwd=root).decode().split("\0")
    phrases = private_phrases(book)
    failures = []
    secrets = root / "config/local.secrets.yaml"
    if secrets.is_symlink():
        failures.append({"path": "config/local.secrets.yaml", "reason": "secret store must not be a symlink"})
    elif secrets.exists() and (stat.S_IMODE(secrets.stat().st_mode) & 0o177):
        failures.append({"path": "config/local.secrets.yaml", "reason": "secret store permissions wider than 0600"})
    for name in filter(None, files):
        if staged:
            payload = subprocess.check_output(["git", "show", f":{name}"], cwd=root)
        elif (root / name).is_file():
            payload = (root / name).read_bytes()
        else:
            continue
        reason = inspect(name, payload, phrases)
        if reason:
            failures.append({"path": name, "reason": reason})
    return {"status": "fail" if failures else "pass",
            "scope": "index" if staged else "tracked working tree",
            "files_checked": len(list(filter(None, files))),
            "private_phrase_check": book is not None, "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--book", type=Path, help="Private book directory for phrase checks")
    args = parser.parse_args()
    if args.book is not None and not (args.book / "segments").is_dir():
        parser.error("--book must contain an existing segments directory")
    result = audit(Path.cwd(), staged=args.staged, book=args.book)
    print(json.dumps(result, indent=2))
    raise SystemExit(result["status"] != "pass")
