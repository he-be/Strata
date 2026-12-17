# Three stages on one Linux PC (a stand-in for three Jetson boards)

What `docs/JETSON_ORIN.md` ("Three stages on one PC") was measured with, as run on llm-server (paths are that PC's:
`/root/strata-link` for this checkout, `/root/models/Qwen4-35B-A3B-GGUF`, `/root/strata/Strata/.venv` for the server's Python).

1. `net.sh up 1gbit 100us`: board A in the root namespace, B and C in namespaces `nsB` / `nsC`, veth links
   10.77.1.0/24 (A-B) and 10.77.2.0/24 (B-C), `tc netem` on each end. `net.sh shape none` lifts the limit, `net.sh down` removes it all.
   `bw.py` checks the rate (`ip netns exec nsB python3 bw.py srv 10.77.1.2 &` then `python3 bw.py cli 10.77.1.2 200`).
2. Keys: `strata --stage-keygen DIR board-a|b|c`, then A and C hold B's certificate and B holds A's and C's (`peers/`).
3. `worker.sh c nsC 10.77.2.2 27`, then `worker.sh b nsB 10.77.1.2 14 27 10.77.2.2:7841` (in tmux each).
4. `main.sh main-split.json PORT`: the server with the main process (`--layer-split 14 --split-device 0 --remote-stage 10.77.1.2:7841`).
5. `bench.py PORT LABEL`: three short prompts and one ~4K-token prompt, temperature 0; decode tok/s, prompt tok/s, an md5 of each answer.
