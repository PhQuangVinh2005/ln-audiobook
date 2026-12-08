#!/usr/bin/env bash
# Idempotent, user-space conda setup. Large-download consent is external.
# Without --install this only creates environments. --install replays pip locks.
set -euo pipefail
cd "$(dirname "$0")/.."
for name in lnab lnab-llm lnab-tts; do
    if ! conda env list --json | python -c 'import json,sys; n=sys.argv[1]; sys.exit(not any(p.rsplit("/",1)[-1]==n for p in json.load(sys.stdin)["envs"]))' "$name"; then
        packages=(python=3.12 pip)
        if [[ "$name" == lnab ]]; then packages+=(ffmpeg); fi
        if [[ -f "environment/$name.conda.lock.txt" ]]; then
            conda create --yes --name "$name" --file "environment/$name.conda.lock.txt"
        else
            conda create --yes --name "$name" --override-channels --channel conda-forge "${packages[@]}"
        fi
    fi
done
if [[ "${1:-}" == "--install" ]]; then
    # Explicit CUDA index selection keeps torch 2.8 on cu128, not an older wheel.
    uv pip install --python "$(conda run -n lnab-tts python -c 'import sys; print(sys.executable)')" \
        --torch-backend cu128 --requirements environment/lnab-tts.pip.lock.txt
    uv pip install --python "$(conda run -n lnab python -c 'import sys; print(sys.executable)')" \
        --requirements environment/lnab.pip.lock.txt
fi
