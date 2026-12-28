#!/usr/bin/env bash
# Download llama.cpp (MIT) and Qwen2.5-1.5B-Instruct GGUF (Apache-2.0), then check SHA-256 sums. Linux x64.
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p models
GGUF=models/qwen2.5-1.5b-instruct-q4_k_m.gguf
if [ ! -x models/llama-b13741/llama-server ]; then
  curl -fsSL -o models/llama.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13741/llama-b13741-bin-ubuntu-x64.tar.gz
  echo "dda15a9f84e1ce4931411e67c59cda3fd79e599b293f6414f4fe41cd4bae6c00  models/llama.tar.gz" | sha256sum -c
  tar xzf models/llama.tar.gz -C models
fi
[ -f "$GGUF" ] || curl -fsSL -o "$GGUF" https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf
echo "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  $GGUF" | sha256sum -c
