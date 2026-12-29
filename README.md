<div align="center">

# 🎤 Roxy — Free Open-Source Singing Coach Bot

**Sing into Telegram. Get your song recognised, your vocals graded out of 100, and timestamped coaching on pitch slips, slowdowns, breath support, and accent slips — hosted 100% free on Render.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/Ryujin-Amane/roxy/actions/workflows/ci.yml/badge.svg)](https://github.com/Ryujin-Amane/roxy/actions/workflows/ci.yml)
[![Render Free Tier](https://img.shields.io/badge/Render-Free%20Tier%20Ready-46E3B7.svg)](docs/DEPLOY_RENDER.md)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Ryujin-Amane/roxy)

</div>

---

## ✨ Why Roxy?

Most vocal-scoring tools are either paid apps, locked behind pricey GPU APIs, or only say *"you were 74% accurate"* without telling you **why** or **where**.

**Roxy** brings studio-grade acoustic DSP (Praat + NumPy/SciPy) and optional free-tier multimodal AI into a fast, zero-cost Telegram bot that runs comfortably inside **Render's 512 MB Free Web Service**:

- 🎵 **Automatic Song Recognition** — Identifies tracks via **Shazam** (`shazamio`, zero API keys), lets you search any song via **iTunes + LRCLIB** (`/song`), and can even recognise *a cappella* singing when optional free-tier Gemini is enabled.
- 📊 **7-Dimension Vocal Scorecard (0–100 + Letter Grade)** — Grades **Pitch Accuracy**, **Pitch Stability & Vibrato**, **Rhythm & Timing**, **Key & Scale**, **Tone & Breath Support**, **Dynamics**, and **Diction & Phrasing**.
- ⏳ **Pinpoints Where You Slowed Down** — Detects phrase-level slowdowns, dragged entries, hesitations, and global BPM drift with exact `m:ss` timestamps.
- 🎯 **Finds Recurring Pitch Habits & Slips** — Spots flat/sharp notes, vocal scoops, and recurring scale-degree biases (e.g., *"your 6th degree in C major sits ~32¢ flat"*).
- 🗣 **Diction, Vowels & Accent Slips** — Measures consonant attack clarity and vowel hold via DSP; add an optional free **Google AI Studio (Gemini)** key for word-by-word pronunciation and accent-slip feedback against real lyrics.
- 🎼 **Visual Pitch & Pacing Map** — Sends back a dark-mode PNG plot of your pitch contour, target notes, slowdown zones, and pitch slips.
- 📎 **Reference Comparison Mode (`/reference`)** — Upload an original or karaoke vocal track and Roxy aligns your singing via banded DTW with automatic key/octave transposition adjustment.

---

## 📸 Example Feedback Report

```text
🎤 Blinding Lights (The Weeknd) · Overall 79/100 (A)
⏱ 0:42 · 🎼 F minor · 🥁 ~171 BPM · 🎵 48 notes

📊 Scorecard — 79/100 (A)
███████░  84 Pitch Accuracy
██████░░  76 Pitch Stability
██████░░  74 Rhythm & Timing
███████░  88 Key & Scale
██████░░  77 Tone & Support
█████░░░  68 Dynamics
██████░░  75 Diction & Phrasing

✅ What worked well
• Key & Scale (88/100): F minor (88% in-scale)
• Sung range: F3–G4 (14 semitones, about 1.2 octaves)

🎯 Flaws & pitch slips
• Pitch slip at 0:24 on Eb4: 41¢ flat.
• Recurring habit: your 6th degree in F minor consistently lands ~26¢ flat.

⏳ Timing & slowdowns
• Pacing slowed around 0:18–0:23 (~24% wider note spacing than your baseline).
• At 0:31: landed 95 ms behind the pulse.

🗣 Diction, vowels & accent slips
• Scooped or slurred into 33% of notes (e.g. 0:11, 0:24) — start cleanly on the vowel centre.

🏋️ How to improve next take
• Groove drill: speak the lyrics in strict rhythm over ~171 BPM before singing the melody.
```

---

## 🏗 Architecture (Built for $0/month)

```
Telegram Voice / Audio (.ogg, .mp3, .m4a, .wav, .flac)
   │
   ├─► imageio-ffmpeg (static binary, mono 22.05 kHz)
   │
   ├─► Song ID & Lyrics
   │     ├─ shazamio (no API key)
   │     └─ iTunes Search + LRCLIB (free lyrics)
   │
   ├─► DSP Engine (Praat / parselmouth + NumPy / SciPy)
   │     ├─ Pitch (F0) & octave-jump repair
   │     ├─ Note segmentation & vibrato detection
   │     ├─ Rhythm, beat grid & slowdown detection
   │     ├─ Krumhansl-Schmuckler key & scale bias
   │     ├─ HNR, jitter, shimmer, H1-H2 breathiness
   │     ├─ Articulation (consonant clarity & scoops)
   │     └─ Banded DTW alignment (transposition-invariant)
   │
   ├─► Coaching & Visuals
   │     ├─ Rule-based coach (always free, offline)
   │     ├─ Optional Gemini free-tier multimodal listener
   │     └─ Matplotlib Pitch & Pacing Map PNG
   │
   └─► Render Free Web Service
         ├─ Telegram long-polling
         └─ aiohttp HTTP server on $PORT (/, /healthz, /metrics)
```

| Component | Free Stack | Cost |
|---|---|---|
| Hosting | Render Free Web Service (512 MB RAM) | $0/mo |
| Audio Decoding | `imageio-ffmpeg` bundled static FFmpeg | $0 |
| Acoustic DSP | `praat-parselmouth`, `numpy`, `scipy` | $0 |
| Song ID & Lyrics | `shazamio`, iTunes Search API, `lrclib.net` | $0 |
| Accent & Lyric AI *(optional)* | Google AI Studio (`ROXY_GEMINI_API_KEY`) | $0 (free tier) |
| Storage (ratings & leaderboards only) | Free **Neon / Supabase** PostgreSQL (`DATABASE_URL`) or SQLite fallback | $0 |

---

## 🚀 Deploy Your Own in 3 Minutes (Free on Render)

1. **Create a bot token** via [@BotFather](https://t.me/BotFather) on Telegram (`/newbot`).
2. *(Optional)* Get a free Gemini key at [Google AI Studio](https://aistudio.google.com/apikey) for word-by-word accent & lyric feedback.
3. Click **Deploy to Render** above (or go to Render → **New +** → **Blueprint** and pick this repo).
4. Paste `TELEGRAM_BOT_TOKEN` and deploy!

Full walkthrough (including keeping the free instance awake with `/healthz`): **[docs/DEPLOY_RENDER.md](docs/DEPLOY_RENDER.md)**.

---

## 💻 Local Development

Requires **Python 3.11+**:

```bash
git clone https://github.com/Ryujin-Amane/roxy.git
cd roxy
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
pip install --no-deps -e .

cp .env.example .env
# Add TELEGRAM_BOT_TOKEN in .env

python -m roxy
```

Run checks:

```bash
ruff check src tests
pytest -q
```

### Docker

```bash
docker build -f docker/Dockerfile -t roxy:latest .
docker run --rm --env-file .env -p 8080:8080 roxy:latest
```

---

## 💬 Bot Commands

| Command | Description |
|---|---|
| *(Send voice/audio)* | Analyse & grade your singing |
| `/song <name>` | Search & lock the song you are singing (or `/song clear`) |
| `/reference` | Upload an original/karaoke track to compare note-by-note |
| `/clearref` | Clear your saved reference track |
| `/history` | View your last 10 takes and score average |
| `/stats` | View your personal rating averages & community rank |
| `/leaderboard` | Best average singing ratings, highest takes & most active singers |
| `/settings` | Toggle pitch chart PNG and AI accent coach |
| `/help` | Show usage tips & command list |

---

## 🔒 Privacy & Ephemeral Audio

- `ROXY_EPHEMERAL_AUDIO=1` (default) deletes every uploaded audio clip immediately after analysis.
- Without `ROXY_GEMINI_API_KEY`, **all vocal analysis runs locally inside your Render container** — no audio leaves your server.
- If you enable Google AI Studio's free-tier `ROXY_GEMINI_API_KEY`, keep in mind Google's free-tier terms allow Google to train on submitted inputs.

---

## 🤝 Contributing

Contributions are welcome! Check [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.

## 📄 License

[MIT](LICENSE)
