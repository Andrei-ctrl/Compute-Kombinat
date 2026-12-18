# LAN Qwen runtime canary — 2026-12-18

This is a short diagnostic canary, not an A+ qualification. It was run from
Linux against the Windows and Linux RPC workers while the dashboard services
remained up.

## Command identity

```text
llama-cli \
  --model /var/lib/compute-kombinat/models/Qwen2.5-14B-Instruct-Q4_K_M.gguf \
  --rpc 192.168.1.3:50052,192.168.1.14:50053 \
  --device RPC0,RPC1,RPC2,RPC3 \
  --tensor-split 4,10,4,31 --fit off \
  --ctx-size 512 --n-predict 2 --prompt OK \
  --no-warmup --flash-attn off --single-turn
```

Runtime: llama.cpp `b11200-81bc6b83f`; model Qwen2.5 14B Instruct
`Q4_K_M`; exit code `0`. The process loaded the model and generated two
tokens without `0xc0000409`, malformed RPC, or connection-reset errors.

## Runtime placement evidence

The verbose log emitted the following layer assignment:

| Device | Endpoint | Layers |
|---|---|---:|
| RPC0 | Windows `192.168.1.3:50052` | 0–3 |
| RPC1 | Windows `192.168.1.3:50052` | 4–13 |
| RPC2 | Linux `192.168.1.14:50053` | 14–17 |
| RPC3 | Linux `192.168.1.14:50053` | 18–48 |

The final model buffers were approximately 665.66 MiB (Windows GPU),
1551.99 MiB (Windows CPU), 628.27 MiB (Linux Vulkan) and 5302.46 MiB (Linux
CPU), with 417.66 MiB CPU-mapped. The runtime reported `49/49` layers
offloaded. The two-token decode was about 1.20 tok/s after an 7.71 s prompt
evaluation; these numbers are diagnostic only.

An earlier canary without an explicit tensor split let automatic fitting place
the final model on the largest Linux device. This is why the coordinator must
pass the frozen `--device` and `--tensor-split` values together and why the
placement evidence must be taken from the final runtime load, not the fit
probe.

## Qualification status

This clears the Qwen runtime-placement and crash-workaround canary gate for
the exact command above. It does not clear the default-flag comparison, the
30-minute A+ sustained run, mobile qualification, or recovery testing.
