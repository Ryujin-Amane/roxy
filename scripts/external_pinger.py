#!/usr/bin/env python3
"""Zero-dependency external pinger you can host anywhere for free.

Host on any free micro-VM, Raspberry Pi, Termux, GitHub Actions, or container.
Uses only Python's standard library (`urllib.request`).

Examples:
    python scripts/external_pinger.py https://your-app.onrender.com/ping
    ROXY_PING_URLS="https://app1.onrender.com/ping,https://app1.onrender.com/healthz" python scripts/external_pinger.py
    python scripts/external_pinger.py --once https://your-app.onrender.com/ping
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
import urllib.error
import urllib.request


def ping(url: str, timeout: float = 20.0) -> tuple[bool, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "RoxyExternalPinger/1.0",
            "Cache-Control": "no-cache",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(64).decode("utf-8", "replace").strip()
            return 200 <= resp.status < 400, f"HTTP {resp.status} ({body})"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="External keep-alive pinger for Roxy")
    parser.add_argument("urls", nargs="*", help="URLs to ping (defaults to ROXY_PING_URLS)")
    parser.add_argument("--interval", type=float, default=480.0, help="Seconds between cycles (default: 480)")
    parser.add_argument("--jitter", type=float, default=30.0, help="Random +/- jitter in seconds")
    parser.add_argument("--once", action="store_true", help="Ping once and exit")
    args = parser.parse_args()

    raw_urls = args.urls or [
        u.strip()
        for u in os.environ.get("ROXY_PING_URLS", "").split(",")
        if u.strip()
    ]
    if not raw_urls:
        print("Provide at least one URL as an argument or via ROXY_PING_URLS.", file=sys.stderr)
        return 2

    while True:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        all_ok = True
        for url in raw_urls:
            ok, info = ping(url)
            all_ok = all_ok and ok
            print(f"[{stamp}] {'OK  ' if ok else 'FAIL'} {url} -> {info}", flush=True)

        if args.once:
            return 0 if all_ok else 1

        sleep_for = max(30.0, args.interval + random.uniform(-args.jitter, args.jitter))
        time.sleep(sleep_for)


if __name__ == "__main__":
    raise SystemExit(main())
