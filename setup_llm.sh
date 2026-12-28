#!/usr/bin/env bash
# Download llama.cpp (MIT) and two Qwen GGUF models (Apache-2.0), then check SHA-256 sums. Linux x64.
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p models
if [ ! -x models/llama-b13741/llama-server ]; then
  curl -fsSL -o models/llama.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13741/llama-b13741-bin-ubuntu-x64.tar.gz
  echo "dda15a9f84e1ce4931411e67c59cda3fd79e599b293f6414f4fe41cd4bae6c00  models/llama.tar.gz" | sha256sum -c
  tar xzf models/llama.tar.gz -C models
fi
fetch() {  # file, SHA-256, URL
  [ -f "models/$1" ] || curl -fsSL -o "models/$1" "$3"
  echo "$2  models/$1" | sha256sum -c
}
HF=https://huggingface.co/Qwen
fetch qwen2.5-1.5b-instruct-q4_k_m.gguf 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e \
  $HF/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf
fetch Qwen3-4B-Q4_K_M.gguf 7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5 \
  $HF/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf
