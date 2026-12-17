#!/bin/bash
# Three "boards" on one host: A (main) in the root namespace, B and C in their own network namespaces.
#   A 10.77.1.1 <-> B 10.77.1.2   (vab0/vab1)      B 10.77.2.1 <-> C 10.77.2.2   (vbc0/vbc1)
# usage: net.sh up [RATE] [DELAY]   (RATE e.g. 1gbit or none; DELAY one-way, e.g. 100us)  |  net.sh down  |  net.sh shape RATE DELAY
set -e
rate=${2:-1gbit}; delay=${3:-100us}
shape() {
  for d in "vab0:" "vab1:nsB" "vbc0:nsB" "vbc1:nsC"; do
    dev=${d%%:*}; ns=${d##*:}; x=""; [ -n "$ns" ] && x="ip netns exec $ns"
    $x tc qdisc del dev $dev root 2>/dev/null || true
    if [ "$rate" != none ]; then $x tc qdisc add dev $dev root netem delay $delay rate $rate limit 100000; fi
  done
}
case "$1" in
  up)
    ip netns add nsB; ip netns add nsC
    ip link add vab0 type veth peer name vab1; ip link set vab1 netns nsB
    ip link add vbc0 type veth peer name vbc1; ip link set vbc0 netns nsB; ip link set vbc1 netns nsC
    ip addr add 10.77.1.1/24 dev vab0; ip link set vab0 up mtu 1500
    ip netns exec nsB ip addr add 10.77.1.2/24 dev vab1; ip netns exec nsB ip link set vab1 up mtu 1500
    ip netns exec nsB ip addr add 10.77.2.1/24 dev vbc0; ip netns exec nsB ip link set vbc0 up mtu 1500
    ip netns exec nsC ip addr add 10.77.2.2/24 dev vbc1; ip netns exec nsC ip link set vbc1 up mtu 1500
    ip netns exec nsB ip link set lo up; ip netns exec nsC ip link set lo up
    shape ;;
  shape) shape ;;
  down) ip link del vab0 2>/dev/null || true; ip netns del nsB 2>/dev/null || true; ip netns del nsC 2>/dev/null || true ;;
esac
