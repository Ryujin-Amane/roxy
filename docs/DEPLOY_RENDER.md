# Deploying Roxy for Free on Render

Roxy is engineered to run completely free on a **Render Free Web Service** (512 MB RAM, 0.1 CPU).

## 1. Create Your Telegram Bot Token

1. Open Telegram and message [@BotFather](https://t.me/BotFather).
2. Send `/newbot` and follow the prompts to choose a name and username.
3. Copy the **HTTP API token** (looks like `123456789:ABCdef...`).

*(Optional)* Want word-by-word **accent & pronunciation slip** listening plus a cappella AI song recognition?
1. Go to [Google AI Studio](https://aistudio.google.com/apikey) and create a **free** API key (`ROXY_GEMINI_API_KEY`).
2. Note: Roxy works completely without it using its built-in Praat/DSP coach.

## 2. Deploy via Render Blueprint (`render.yaml`)

1. Push this repository to a public (or private) GitHub repo.
2. Sign in at [render.com](https://render.com) (Hobby / Free plan — no credit card required for free Web Services).
3. Click **New +** → **Blueprint**.
4. Connect your GitHub repository. Render will automatically read `render.yaml`.
5. When prompted for environment variables:
   - `TELEGRAM_BOT_TOKEN` *(required)* — paste your `@BotFather` token.
   - `DATABASE_URL` *(recommended for persistent leaderboards, free forever)* — paste a free **Neon** ([neon.tech](https://neon.tech)) or **Supabase** ([supabase.com](https://supabase.com)) PostgreSQL connection string (`postgresql://...`). Only ratings, song titles, and usage counts are stored — **never audio**. Leave blank to fall back to local SQLite.
   - `ROXY_GEMINI_API_KEY` *(optional)* — paste your free Google AI Studio key, or leave blank.
   - `ROXY_ADMIN_IDS` *(optional)* — your numeric Telegram user ID from `@userinfobot` (enables `/admin`).
   - `ROXY_PUBLIC_URL` *(optional)* — your Render URL (e.g. `https://roxy.onrender.com`).
6. Click **Apply** and wait ~2–3 minutes for the build.

## 3. Keeping the Free Tier Responsive (Self-Ping + UptimeRobot)

Render Free Web Services spin down after **15 minutes of no inbound HTTP requests**.
Roxy includes **built-in self-pinging** (auto-reads Render's `RENDER_EXTERNAL_URL`) plus ultra-light `/ping` and `/healthz` endpoints (`GET` and `HEAD`) for free external monitors like **UptimeRobot**, **GitHub Actions**, or **Cloudflare Workers**.

See [docs/KEEP_ALIVE.md](KEEP_ALIVE.md) for full setup instructions.

## 4. Deploying with Docker on Render

If you prefer creating a Web Service manually on Render and choosing **Docker** as the Runtime, Render automatically uses the root [`Dockerfile`](../Dockerfile) (which bundles `ffmpeg`, `ca-certificates`, and pre-built Python wheels). Simply set `TELEGRAM_BOT_TOKEN` in Render's Environment tab.
