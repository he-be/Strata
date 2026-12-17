#!/bin/bash
# worker.sh NAME NS BIND BEGIN [END NEXT]   (runs in network namespace NS on the 3090)
name=$1; ns=$2; bind=$3; begin=$4; end=$5; next=$6
relay=""; [ -n "$end" ] && relay="--stage-end $end --stage-next $next"
ulimit -l unlimited
exec ip netns exec $ns env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 STRATA_NO_ARENA_THP=1   STRATA_STAGE_TLS=/root/strata-link/orin-sim/tls-$name ${EXTRA_ENV:-}   /root/strata-link/build-link/strata --serve --stage-worker 7841 --stage-begin $begin $relay --stage-bind $bind   --pack /root/models/Qwen4-35B-A3B-GGUF/Q8_0/pack-trunk40 --native /root/models/Qwen4-35B-A3B-GGUF/Q8_0/trunk40.gguf --native-dense-gguf /root/models/Qwen4-35B-A3B-GGUF/Q8_0/trunk40.gguf   --ple-gguf /root/models/Qwen4-35B-A3B-GGUF/Q8_0/ple-IQ4_NL-from-UD-Q4_K_XL-00002-of-00002.gguf   --expert-profile /root/strata-main/run/expert-profile.bin --expert-cache ${CACHE:-1600} --prefill 4096   --spec 2 --max-context 32768 --kv int8 > /root/strata-link/orin-sim/worker-$name.log 2>&1
