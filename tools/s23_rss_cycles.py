import argparse
import datetime as dt
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ADB = r"C:\Android\platform-tools\adb.exe"
SERIAL = "192.168.250.16:46475"
ENDPOINT = "192.168.250.16:50052"
DEFAULT_LLAMA = str(Path.home() / r"llama-b11200-win-cuda\llama-cli.exe")
MODEL = os.path.expandvars(
    r"%USERPROFILE%\.ollama\models\blobs\sha256-7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa"
)
PACKAGE = "com.orailnoor.privatelm"
STATUS_REL = "files/cluster_worker_status.json"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run_adb(args, timeout=15):
    cmd = [ADB, "-s", SERIAL] + args
    last_error = None
    for attempt in range(3):
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=CREATE_NO_WINDOW,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(0.5)
    raise RuntimeError(f"adb failed for {args!r}: {last_error}")


def read_status():
    for _ in range(5):
        try:
            proc = run_adb(["shell", "run-as", PACKAGE, "cat", STATUS_REL], timeout=8)
        except Exception:
            time.sleep(0.2)
            continue
        text = (proc.stdout or "").strip()
        if proc.returncode == 0 and text:
            try:
                return json.loads(text.splitlines()[-1])
            except Exception:
                pass
        time.sleep(0.15)
    return None


def as_int(value):
    try:
        return int(value)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--n-predict", type=int, default=12)
    parser.add_argument("--llama", default=DEFAULT_LLAMA)
    parser.add_argument("--out-dir", default=r"D:\models\diagnostics")
    args = parser.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out_dir) / f"s23_rss_cycles_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"

    def log(message):
        line = f"{dt.datetime.now().strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log(f"Output directory: {out_dir}")
    log(f"ADB serial: {SERIAL}")
    log(f"RPC endpoint: {ENDPOINT}")
    log(f"llama-cli: {args.llama} exists={os.path.exists(args.llama)}")
    log(f"model: {MODEL} exists={os.path.exists(MODEL)} size={os.path.getsize(MODEL) if os.path.exists(MODEL) else None}")

    pre = read_status()
    log(f"Initial status: {json.dumps(pre, ensure_ascii=False)}")
    if not pre or pre.get("state") != "running":
        log("Worker is not in running state; aborting.")
        return 1
    if pre.get("peer"):
        log(f"Worker already has peer {pre.get('peer')}; refusing to start cycles.")
        return 1

    ps_before = run_adb(["shell", "sh", "-c", "ps -A | grep com.orailnoor.privatelm"], timeout=10)
    log(f"Processes before: {ps_before.stdout.strip()}")
    pid_before = re.search(r"\s(\d+)\s+\d+\s+.*com\.orailnoor\.privatelm:cluster", ps_before.stdout or "")
    pid_before = pid_before.group(1) if pid_before else None
    log(f"Worker pid before: {pid_before}")

    baseline_samples = []
    for i in range(5):
        st = read_status()
        if st:
            baseline_samples.append(as_int(st.get("heldMb")))
        time.sleep(1.0)
    baseline_samples = [x for x in baseline_samples if x is not None]
    baseline_mb = statistics.median(baseline_samples) if baseline_samples else as_int(pre.get("heldMb"))
    log(f"Baseline heldMb samples={baseline_samples} median={baseline_mb}")

    cli_args = [
        args.llama,
        "--rpc", ENDPOINT,
        "-m", MODEL,
        "-p", "The capital of France is",
        "-n", str(args.n_predict),
        "-c", str(args.ctx),
        "-b", "128",
        "-ub", "128",
        "--temp", "0",
        "--single-turn",
    ]
    log("llama-cli args: " + " ".join(cli_args))

    results = []
    for cycle in range(1, args.cycles + 1):
        pre_cycle = read_status()
        pre_cycle_mb = as_int(pre_cycle.get("heldMb")) if pre_cycle else None
        cycle_log = out_dir / f"cycle_{cycle:02d}_llama.log"
        t0 = time.time()
        peak_mb = 0
        peer_seen = False
        status_samples = []
        timed_out = False

        log(f"Cycle {cycle}/{args.cycles}: start pre={pre_cycle_mb} MB state={pre_cycle.get('state') if pre_cycle else None}")
        with open(cycle_log, "wb") as handle:
            proc = subprocess.Popen(
                cli_args,
                cwd=os.path.dirname(args.llama),
                stdout=handle,
                stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW,
            )
            while proc.poll() is None:
                st = read_status()
                now = time.time()
                if st:
                    held = as_int(st.get("heldMb")) or 0
                    peak_mb = max(peak_mb, held)
                    peer = st.get("peer")
                    if peer:
                        peer_seen = True
                    status_samples.append({
                        "t": round(now - t0, 2),
                        "heldMb": held,
                        "ramMb": as_int(st.get("ramMb")),
                        "peer": peer,
                    })
                if now - t0 > 240:
                    timed_out = True
                    proc.kill()
                    proc.wait()
                    break
                time.sleep(0.75)
            rc = proc.wait()
        t_end = time.time()
        duration = round(t_end - t0, 1)
        text = cycle_log.read_text(encoding="utf-8", errors="replace")
        has_exiting = "Exiting..." in text
        has_perf = any(marker in text for marker in ("llama_perf", "prompt eval time", "eval time", "Prompt:", "t/s"))
        rpc_error = any(marker.lower() in text.lower() for marker in (
            "RPC server version mismatch", "RPC handshake failed", "Failed to connect", "failed to connect to"
        ))
        tail = "\n".join(text.strip().splitlines()[-8:])

        post = []
        for delay in (0, 3, 8, 15):
            target = t_end + delay
            remaining = target - time.time()
            if remaining > 0:
                time.sleep(remaining)
            st = read_status()
            post.append({
                "delay_s": delay,
                "heldMb": as_int(st.get("heldMb")) if st else None,
                "ramMb": as_int(st.get("ramMb")) if st else None,
                "peer": st.get("peer") if st else None,
                "state": st.get("state") if st else None,
            })

        final_post = next((p["heldMb"] for p in reversed(post) if p["heldMb"] is not None), None)
        result = {
            "cycle": cycle,
            "rc": rc,
            "timed_out": timed_out,
            "duration_s": duration,
            "pre_mb": pre_cycle_mb,
            "peak_mb": peak_mb,
            "peer_seen": peer_seen,
            "post": post,
            "post_15s_mb": final_post,
            "delta_vs_baseline_mb": (final_post - baseline_mb) if final_post is not None and baseline_mb is not None else None,
            "has_exiting": has_exiting,
            "has_perf": has_perf,
            "rpc_error": rpc_error,
            "status_sample_count": len(status_samples),
            "output_tail": tail,
        }
        results.append(result)
        log(
            f"Cycle {cycle}: rc={rc} timeout={timed_out} dur={duration}s peer_seen={peer_seen} "
            f"peak={peak_mb} post={[p['heldMb'] for p in post]} exiting={has_exiting} perf={has_perf} rpc_error={rpc_error}"
        )
        log("  client tail: " + " | ".join(tail.splitlines()[-3:]))
        if rpc_error and not peer_seen and peak_mb <= (baseline_mb or 0) + 20:
            log("Aborting: RPC handshake/connection failed and worker RSS never rose; cycles are not valid load tests.")
            summary_abort = {
                "stamp": stamp,
                "serial": SERIAL,
                "endpoint": ENDPOINT,
                "model": MODEL,
                "ctx": args.ctx,
                "n_predict": args.n_predict,
                "baseline_mb": baseline_mb,
                "baseline_samples_mb": baseline_samples,
                "worker_pid_before": pid_before,
                "results": results,
                "complete": False,
                "aborted_reason": "RPC handshake/connection failed and worker RSS never rose",
            }
            with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
                json.dump(summary_abort, handle, ensure_ascii=False, indent=2)
            return 2
        # Persist partial summary after each cycle.
        with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
            json.dump({
                "stamp": stamp,
                "serial": SERIAL,
                "endpoint": ENDPOINT,
                "model": MODEL,
                "ctx": args.ctx,
                "n_predict": args.n_predict,
                "baseline_mb": baseline_mb,
                "baseline_samples_mb": baseline_samples,
                "worker_pid_before": pid_before,
                "results": results,
                "complete": False,
            }, handle, ensure_ascii=False, indent=2)

    final_status = read_status()
    ps_after = run_adb(["shell", "sh", "-c", "ps -A | grep com.orailnoor.privatelm"], timeout=10)
    log(f"Final status: {json.dumps(final_status, ensure_ascii=False)}")
    log(f"Processes after: {ps_after.stdout.strip()}")
    pid_after_match = re.search(r"\s(\d+)\s+\d+\s+.*com\.orailnoor\.privatelm:cluster", ps_after.stdout or "")
    pid_after = pid_after_match.group(1) if pid_after_match else None

    try:
        lc = run_adb(["shell", "logcat", "-d", "-t", "12000"], timeout=25)
        raw_lines = (lc.stdout or "").splitlines()
        pattern = re.compile(r"LlamaJNI|ClusterWorker|lmkd|lowmemory|low memory|com\.orailnoor\.privatelm:cluster|Killing|RPC client", re.I)
        filtered = [line for line in raw_lines if pattern.search(line)]
        (out_dir / "logcat_filtered.txt").write_text("\n".join(filtered[-3000:]), encoding="utf-8")
        lmkd_lines = [line for line in filtered if "lmkd" in line.lower()]
        disconnect_lines = [line for line in filtered if "RPC client disconnected" in line]
        connected_lines = [line for line in filtered if "RPC client connected" in line]
        worker_exit_lines = [line for line in filtered if "Worker exited" in line]
        log(
            f"Logcat filtered={len(filtered)} connected={len(connected_lines)} "
            f"disconnected={len(disconnect_lines)} lmkd={len(lmkd_lines)} worker_exit={len(worker_exit_lines)}"
        )
    except Exception as exc:  # noqa: BLE001
        log(f"Logcat collection failed: {exc}")
        lmkd_lines, disconnect_lines, connected_lines, worker_exit_lines = [], [], [], []

    summary = {
        "stamp": stamp,
        "serial": SERIAL,
        "endpoint": ENDPOINT,
        "model": MODEL,
        "model_size_bytes": os.path.getsize(MODEL),
        "ctx": args.ctx,
        "n_predict": args.n_predict,
        "baseline_mb": baseline_mb,
        "baseline_samples_mb": baseline_samples,
        "worker_pid_before": pid_before,
        "worker_pid_after": pid_after,
        "worker_restarted": pid_before is not None and pid_after is not None and pid_before != pid_after,
        "final_status": final_status,
        "results": results,
        "logcat_counts": {
            "connected": len(connected_lines),
            "disconnected": len(disconnect_lines),
            "lmkd": len(lmkd_lines),
            "worker_exit": len(worker_exit_lines),
        },
        "complete": True,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    # Markdown report
    lines = [
        "# S23 RPC connect/disconnect RSS cycles",
        "",
        f"- Stamp: `{stamp}`",
        f"- ADB (network): `{SERIAL}`",
        f"- RPC endpoint: `{ENDPOINT}`",
        f"- Model: `qwen3:0.6b` blob `{os.path.basename(MODEL)}` ({os.path.getsize(MODEL) / (1024*1024):.1f} MiB)",
        f"- Args: `-c {args.ctx} -b 128 -ub 128 -n {args.n_predict} --temp 0 --single-turn`",
        f"- Baseline worker RSS (`heldMb`, VmRSS): {baseline_mb} MB (samples: {baseline_samples})",
        f"- Worker PID: {pid_before} -> {pid_after} (restarted={summary['worker_restarted']})",
        f"- Logcat: connected={len(connected_lines)}, disconnected={len(disconnect_lines)}, lmkd={len(lmkd_lines)}, exit={len(worker_exit_lines)}",
        "",
        "| Cycle | rc | Peer seen | Duration s | Pre MB | Peak MB | Post +0s | +3s | +8s | +15s | Delta vs baseline MB |",
        "|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        post_map = {p["delay_s"]: p["heldMb"] for p in r["post"]}
        lines.append(
            f"| {r['cycle']} | {r['rc']} | {'yes' if r['peer_seen'] else 'no'} | {r['duration_s']} | "
            f"{r['pre_mb']} | {r['peak_mb']} | {post_map.get(0)} | {post_map.get(3)} | {post_map.get(8)} | {post_map.get(15)} | "
            f"{r['delta_vs_baseline_mb']} |"
        )
    lines += ["", f"Final status: `{json.dumps(final_status, ensure_ascii=False)}`", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"Complete. Report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
