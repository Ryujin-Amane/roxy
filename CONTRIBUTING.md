# Contributing to Roxy

Thanks for helping keep Roxy free, lightweight, and genuinely useful for singers!

## Local Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

## Before Opening a Pull Request

1. Keep dependencies lean so Roxy continues to run cleanly inside Render's 512 MB free tier.
2. Run the linter and tests:
   ```bash
   ruff check src tests
   pytest -q
   ```
3. Do not commit `.env`, SQLite files, or sample user audio.
