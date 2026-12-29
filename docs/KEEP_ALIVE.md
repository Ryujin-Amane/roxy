# Keeping Roxy Awake 24/7 on Render's Free Tier

Render Free Web Services spin down after **15 minutes** without inbound HTTP traffic (you get 750 free instance hours/month — enough to keep 1 service running continuously).

Roxy gives you **both** built-in self-pinging and multiple free external pinger options.

---

## 1. Built-in Self-Pinging Methods (Automatic)

Roxy automatically runs 4 keep-alive methods in the background whenever `ROXY_SELF_PING=1` (default):

1. **External-Ingress Rotating Self-Pinger:** Auto-reads `RENDER_EXTERNAL_URL` (injected by Render) or `ROXY_PUBLIC_URL`, and alternates `GET` / `HEAD` requests across `/ping`, `/healthz`, and `/status` every ~8 minutes (`ROXY_PING_INTERVAL=480` ± 30s jitter).
2. **Multi-Target Heartbeat Pinger (`ROXY_PING_TARGETS`):** Comma-separated extra URLs (e.g., Healthchecks.io dead-man's switch or companion apps) pinged on the same cadence.
3. **Local Loopback Watchdog (`ROXY_LOCAL_WATCHDOG=1`):** Verifies `http://127.0.0.1:$PORT/ping` stays responsive.
4. **Telegram API Heartbeat:** Periodically calls `bot.get_me()` to keep Telegram Bot API connectivity healthy.

Inspect live keep-alive counters anytime at `GET /status` or `GET /healthz`.

---

## 2. Free External Pinging Methods (Recommended Backup)

Using **one** external pinger alongside Roxy's self-pinger ensures the service wakes right back up even after Render's daily platform restart.

### Option A: UptimeRobot (Easiest — 100% Free, 5-Min Interval)

1. Create a free account at [uptimerobot.com](https://uptimerobot.com/).
2. Click **Add New Monitor**:
   - **Monitor Type:** `HTTP(s)` (or `Keyword`)
   - **Friendly Name:** `Roxy Singing Bot`
   - **URL:** `https://<your-service>.onrender.com/ping`
   - **Monitoring Interval:** `5 minutes`
   - *(If using Keyword monitor)* Keyword: `pong`
3. Save! Roxy supports both `HEAD` and `GET` on `/ping` and `/healthz`.

### Option B: Cron-job.org / BetterStack (Free)

- Point a free 10-minute GET job at `https://<your-service>.onrender.com/ping` (returns `200 OK` `pong`).

### Option C: GitHub Actions External Pinger (Included in This Repo)

This repo already includes [.github/workflows/keepalive.yml](../.github/workflows/keepalive.yml):
1. Open your GitHub repo → **Settings** → **Secrets and variables** → **Actions** → **Variables**.
2. Add a variable named `ROXY_PING_URL` with value `https://<your-service>.onrender.com/ping`.
3. GitHub Actions will ping Roxy automatically every 10 minutes.

### Option D: Cloudflare Worker Cron Pinger (100k Free Requests/Day)

Deploy [scripts/cloudflare-worker-pinger.js](../scripts/cloudflare-worker-pinger.js) with [scripts/wrangler.toml.example](../scripts/wrangler.toml.example) via `npx wrangler deploy` on Cloudflare's free tier.

### Option E: Standalone Zero-Dependency Python Pinger

Run [scripts/external_pinger.py](../scripts/external_pinger.py) on any machine, Termux, Raspberry Pi, or free container:

```bash
python scripts/external_pinger.py https://<your-service>.onrender.com/ping
```
