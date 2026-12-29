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
   - `ROXY_GEMINI_API_KEY` *(optional)* — paste your free Google AI Studio key, or leave blank.
   - `ROXY_ADMIN_IDS` *(optional)* — your numeric Telegram user ID from `@userinfobot` (enables `/admin`).
   - `ROXY_PUBLIC_URL` *(optional)* — your Render URL (e.g. `https://roxy.onrender.com`).
6. Click **Apply** and wait ~2–3 minutes for the build.

## 3. Keeping the Free Tier Responsive

- Render Free Web Services spin down after **15 minutes of no inbound HTTP requests**.
- Roxy binds `$PORT` and exposes `GET /healthz` returning `200 OK`.
- If you want Roxy to never sleep between singing sessions, you can point a free uptime monitor (such as UptimeRobot or cron-job.org) at `https://your-service.onrender.com/healthz` every 10–14 minutes. (Render gives 750 free instance hours/month, enough for 1 always-awake service.)
- **Ephemeral disk note:** Render free instances wipe local disk on restart/redeploy, so `/history` resets across deploys. Audio uploads are deleted immediately after analysis (`ROXY_EPHEMERAL_AUDIO=1`).
