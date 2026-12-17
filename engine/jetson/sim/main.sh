#!/bin/bash
# main.sh CONFIG PORT
ulimit -l unlimited
cd /root/strata-link/terminal
exec /root/strata/Strata/.venv/bin/python /root/strata-link/terminal/serve/server.py --engine strata --config "$1" \
  --tokenizer /root/models/Qwen4-35B-A3B-GGUF/Q8_0/pack-trunk40/tokenizer --no-api-key --host 127.0.0.1 --port "$2" > "${1%.json}.server.out" 2>&1
