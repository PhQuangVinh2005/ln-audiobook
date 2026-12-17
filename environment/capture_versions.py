"""Capture portable history exports, exact conda specs and pip freezes."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def output(args):
    return subprocess.check_output(args, text=True)


def main():
    for name in ("lnab", "lnab-llm", "lnab-tts"):
        history = output(["conda", "env", "export", "-n", name, "--from-history"])
        history = "\n".join(line for line in history.splitlines() if not line.startswith("prefix:")) + "\n"
        (ROOT / f"environment/{name}.yml").write_text(history)
        explicit = output(["conda", "list", "-n", name, "--explicit"])
        (ROOT / f"environment/{name}.conda.lock.txt").write_text(explicit)
        freeze = output(["conda", "run", "-n", name, "python", "-m", "pip", "freeze", "--all"])
        (ROOT / f"environment/{name}.pip.freeze.txt").write_text(freeze)
        versions = json.loads(output(["conda", "run", "-n", name, "python", "-c",
            "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))"]))
        lines = []
        for line in freeze.splitlines():
            if " @ file://" in line:
                package = line.split(" @ ", 1)[0]
                line = f"{package}=={versions[package.lower().replace('_', '-')]}"
            if line.startswith("-e ") and "#egg=ln_audiobook" in line:
                line = "-e ."
            lines.append(line.replace(f"-e {ROOT}", "-e ."))
        lock = "# Portable normalized pip freeze; raw output is in .pip.freeze.txt.\n"
        (ROOT / f"environment/{name}.pip.lock.txt").write_text(lock + "\n".join(lines) + "\n")
    print("Captured three conda history exports, explicit locks and pip freezes.")


if __name__ == "__main__":
    main()
