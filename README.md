# GIPHY Sticker Bot

A Telegram bot that turns a GIPHY creator's GIFs into a **Telegram video sticker pack**, picking an emoji for every sticker with AI (Gemini vision). It can also mix several GIPHY creators into one pack and merge existing sticker packs.

<!-- Demo: record a short screen capture of the bot building a pack, save it as demo.gif and uncomment the line below -->
<!-- ![Demo](demo.gif) -->

## Features

- **Pack from a GIPHY creator**: send a username (e.g. `pusheen`) and the bot builds a video sticker pack from their public GIFs and stickers (up to 120).
- **AI emoji selection**: the first frame of each GIF and its title are sent to the Gemini API, which picks one emoji per sticker. Falls back to 🔥 if the AI is unavailable.
- **Adaptive video compression**: GIFs are converted with FFmpeg to WEBM (VP9) to meet Telegram's video sticker limits (512 px, ≤ 3 s, ≤ 256 KB). If a file is too large, the bot retries with up to 4 increasingly aggressive compression profiles.
- **`/giphymix`**: combines 2 to 10 creators into a single pack, taking GIFs round-robin so each creator is equally represented, and skipping duplicates.
- **`/merge`**: merges existing sticker packs (sent as links or as stickers) into one new pack, sharing the 120-sticker limit fairly between packs. The first 50 stickers are created in a single API call.
- **Robust API usage**: handles Telegram flood limits (HTTP 429 with `retry_after`), reuses HTTP connections, retries failed connections, and keeps all secrets in environment variables.

## How it works

```
GIPHY username
   │
   ├─► GIPHY Search API ── fetch the creator's GIFs (rating G)
   │
   ├─► FFmpeg ── extract first frame ──► Gemini API ── pick an emoji
   │
   ├─► FFmpeg ── GIF → WEBM VP9 (512 px, 30 fps, ≤ 3 s, ≤ 256 KB)
   │
   └─► Telegram Bot API ── createNewStickerSet / addStickerToSet
                              └─► link to the finished pack
```

## Bot commands

| Command | Example | Description |
|---|---|---|
| *(username)* | `pusheen 20` | Builds a pack from one GIPHY creator (optional limit, default 50, max 120) |
| `/giphymix` | `/giphymix pusheen nyan_cat giphy 60` | Mixes several creators into one pack |
| `/merge` | `/merge` then links, then `/done My mix` | Merges existing sticker packs into one |
| `/cancel` | | Cancels a merge in progress |
| `/start`, `/help` | | Shows help |

> The bot's interface messages are currently in Russian.

## Requirements

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) with `libvpx-vp9`, available in `PATH`
- A Telegram bot token (from [@BotFather](https://t.me/BotFather))
- A [GIPHY API key](https://developers.giphy.com/)
- Optional: a [Gemini API key](https://ai.google.dev/) for AI emoji selection

## Setup

```bash
git clone https://github.com/<your-username>/giphy-sticker-bot.git
cd giphy-sticker-bot
pip install -r requirements.txt

cp .env.example .env      # then fill in your keys
set -a; source .env; set +a   # load the variables into the shell (Linux / macOS)

python bot.py
```

On Windows (PowerShell), set the variables with `$env:TG_BOT_TOKEN="..."` etc. before running `python bot.py`.

## Configuration

| Variable | Required | Description |
|---|---|---|
| `TG_BOT_TOKEN` | yes | Telegram bot token |
| `GIPHY_API_KEY` | yes | GIPHY API key |
| `GEMINI_API_KEY` | no | Enables AI emoji selection |
| `GEMINI_MODEL` | no | Gemini model name (default: `gemini-3.5-flash-lite`) |

Limits such as the default pack size or the merge session timeout are constants at the top of `bot.py`.

## Tech stack

Python · Telegram Bot API · GIPHY API · Gemini API · FFmpeg (VP9) · `requests`

## Notes

- Content is fetched only through the official GIPHY API, filtered to rating G. Sticker packs are created on behalf of the Telegram user who sends the request.
- The bot uses long polling (`getUpdates`), so it only runs while `bot.py` is running; no server is required to try it locally.
