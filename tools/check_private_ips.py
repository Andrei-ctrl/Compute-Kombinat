"""Reject newly committed copies of local inventory IPs without logging them."""
import ipaddress
from pathlib import Path
import re
import subprocess
import sys

IP = re.compile(rb"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def local_addresses():
    addresses = set()
    for path in (Path(".env"), Path("cluster-dashboard/.env")):
        if not path.is_file():
            continue
        for raw in IP.findall(path.read_bytes()):
            try:
                address = ipaddress.IPv4Address(raw.decode("ascii"))
            except ValueError:
                continue
            if not (address.is_loopback or address.is_unspecified or address.is_multicast):
                addresses.add(raw)
    return addresses


def main(revisions):
    addresses = local_addresses()
    if not addresses:
        return 0
    command = ["git", "log", "--no-color", "--no-ext-diff", "--format=",
               "--diff-merges=first-parent", "-p", "-U0", revisions, "--"]
    found = False
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for line in process.stdout:
            if line.startswith(b"+") and addresses.intersection(IP.findall(line)):
                found = True
    if process.returncode:
        return process.returncode
    if found:
        print("Push blocked: local inventory IP in outgoing history. Sanitize the commit.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
