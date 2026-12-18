# LAN runtime canary — 2026-12-18

Purpose: verify the LAN RPC path and collect real layer-placement evidence
without changing the dashboard's active deployment.

## Invocation

```text
llama-cli \
  --model /var/lib/compute-kombinat/models/stories15M-q4_0.gguf \
  --rpc 192.168.1.3:50052,192.168.1.14:50053 \
  --device RPC0,RPC1,RPC2,RPC3 \
  --ctx-size 128 --n-predict 4 --prompt OK \
  --no-warmup --flash-attn off --single-turn
```

Runtime: llama.cpp `b11200-81bc6b83f` on Linux; dashboard and RPC services
were left untouched. The command exited successfully after producing four
tokens.

## Observed placement

The verbose runtime log reported:

| Device | Endpoint | Assigned layers |
|---|---|---:|
| RPC0 | `192.168.1.3:50052` | 0 |
| RPC1 | `192.168.1.3:50052` | 1–2 |
| RPC2 | `192.168.1.14:50053` | none for this tiny model |
| RPC3 | `192.168.1.14:50053` | 3–6 |

This is `runtime_verified` evidence for the tiny model and the exact command
above. It proves that both LAN endpoints accept a joint RPC launch and that
the runtime emits device-level layer assignments. It is not a Qwen 14B
qualification, a throughput benchmark, or proof that the default warmup/
Flash-Attention settings are stable.

## Next gate

Repeat the same evidence collection for Qwen2.5-14B with the candidate
diagnostic flags, then compare against the default flags. Only a successful
Qwen load, sustained canary, and 30-minute A+ run may promote the profile.
