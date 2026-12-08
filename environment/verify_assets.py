"""Verify downloaded assets and inventory the local TTS/codec files."""
import json

from fetch_assets import ROOT, EXPECTED_SHA256, digest


def main():
    assets = json.loads((ROOT / "environment/assets.lock.json").read_text())
    for asset in assets:
        path = ROOT / asset["path"]
        sha = digest(path)
        if sha != asset["sha256"] or sha != EXPECTED_SHA256[path.name]:
            raise RuntimeError(f"Checksum mismatch: {path}")
    local = []
    for folder, repo, revision in [
        ("vieneu-v3-turbo", "pnnbao-ump/VieNeu-TTS-v3-Turbo", "61b85e3d937fbbacb387714180e8182823512523"),
        ("moss-codec", "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"),
    ]:
        for path in sorted((ROOT / "models" / folder).rglob("*")):
            if not path.is_file():
                continue
            # Importing local MOSS custom code can create .pyc files. They are
            # not upstream assets and must not become part of the inventory.
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            local.append({"path": str(path.relative_to(ROOT)), "repo": repo,
                          "revision": revision, "bytes": path.stat().st_size,
                          "sha256": digest(path)})
    (ROOT / "environment/tts-assets.lock.json").write_text(json.dumps(local, indent=2) + "\n")
    print(f"Verified {len(assets)} downloaded assets; inventoried {len(local)} cached TTS/codec files.")


if __name__ == "__main__":
    main()
