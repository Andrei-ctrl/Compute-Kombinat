#!/bin/sh
set -eu

rpc_binary="${RPC_BINARY:-/opt/compute-kombinat/bin/ggml-rpc-server}"
rpc_bind="${RPC_BIND:-0.0.0.0}"
rpc_port="${RPC_PORT:-50053}"
rpc_devices="${RPC_DEVICE_CSV:-CPU}"

if [ ! -x "$rpc_binary" ]; then
    echo "RPC binary is missing or not executable: $rpc_binary" >&2
    exit 1
fi

exec "$rpc_binary" -H "$rpc_bind" -p "$rpc_port" -t "${RPC_THREADS:-4}" -c -d "$rpc_devices"
