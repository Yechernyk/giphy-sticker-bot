import html
import os
import re
import secrets
import sys
import time
import json
import base64
import shutil
import tempfile
import subprocess
from collections import Counter
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ================= CONFIGURATION =================
# Keys are read from environment variables (never hard-code them!)
GIPHY_API_KEY = os.getenv("GIPHY_API_KEY", "")
TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

DEFAULT_LIMIT = 50           # Default number of stickers to fetch (max 120)
MAX_STICKERS_PER_PACK = 120  # Telegram hard limit for video sticker packs
MAX_MERGE_AUTHORS = 10       # Max number of GIPHY authors in one pack (/giphymix)
SESSION_TTL_SECONDS = 1800   # Idle time (s) before a /merge session is reset
MAX_FILE_SIZE_BYTES = 255 * 1024  # 255 KB
DEFAULT_EMOJI = "🔥"         # Fallback emoji when the AI is unavailable
CREATE_BATCH_SIZE = 50       # Telegram can create a pack with up to 50 stickers in one request
PROGRESS_EDIT_INTERVAL = 2.5 # Update the progress message at most once every N seconds
# ================================================

BASE_TG_URL = f"https://api.telegram.org/bot{TG_BOT_TOKEN}"

# One session for all Telegram requests: the connection is reused,
# so no time is spent on a new TLS handshake for every call.
# Retries only on connection errors (the request has not been sent yet).
HTTP = requests.Session()
HTTP.mount("https://", HTTPAdapter(
    pool_connections=4,
    pool_maxsize=4,
    max_retries=Retry(total=3, connect=3, read=0, status=0, backoff_factor=0.3),
))

# Total seconds spent waiting on Telegram flood limits (for timing stats)
flood_stats: Counter = Counter()


def tg_request(method: str, data: dict = None, files: dict = None, timeout: int = 35) -> dict:
    """Generic wrapper for Telegram Bot API requests."""
    url = f"{BASE_TG_URL}/{method}"
    resp = HTTP.post(url, data=data, files=files, timeout=timeout)
    return resp.json()


def send_message(chat_id: int, text: str) -> int | None:
    res = tg_request("sendMessage", {"chat_id": chat_id, "text": text, "parse_mode": "HTML"})
    if res.get("ok"):
        return res["result"]["message_id"]
    return None


def edit_message(chat_id: int, message_id: int, text: str):
    if not message_id:
        return
    tg_request("editMessageText", {
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text,
        "parse_mode": "HTML",
    })


def get_bot_username() -> str:
    res = tg_request("getMe", timeout=15)
    if not res.get("ok"):
        raise RuntimeError(f"Ошибка авторизации бота: {res}")
    return res["result"]["username"]


def sanitize_pack_name(giphy_username: str, bot_username: str, unique_suffix: str = "") -> str:
    clean_user = re.sub(r"[^a-zA-Z0-9]", "_", giphy_username).lower()
    clean_user = re.sub(r"_+", "_", clean_user).strip("_")
    if not clean_user or not clean_user[0].isalpha():
        clean_user = f"g_{clean_user}"

    suffix = f"{unique_suffix}_by_{bot_username}"
    max_prefix_len = 64 - len(suffix)
    prefix = f"giphy_{clean_user}"[:max_prefix_len].rstrip("_")
    return f"{prefix}{suffix}"


def make_pack_title(label: str, bot_username: str) -> str:
    """Sticker pack title. Telegram limit: 64 characters."""
    return f"{label} by @{bot_username}"[:64]


def fetch_user_gifs(username: str, limit: int) -> list[dict]:
    """Searches GIPHY for a given author's GIFs and stickers, with their titles."""
    collected = []
    seen_ids = set()
    username_lower = username.lower().lstrip("@")

    endpoints = [
        "https://api.giphy.com/v1/gifs/search",
        "https://api.giphy.com/v1/stickers/search",
    ]

    for endpoint in endpoints:
        offset = 0
        while len(collected) < limit:
            params = {
                "api_key": GIPHY_API_KEY,
                "q": f"@{username_lower}",
                "limit": 50,
                "offset": offset,
                "rating": "g",
            }
            resp = requests.get(endpoint, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()

            items = data.get("data", [])
            if not items:
                break

            for item in items:
                item_author = (item.get("username") or "").lower()
                gif_id = item.get("id")
                if item_author == username_lower and gif_id not in seen_ids:
                    gif_url = item.get("images", {}).get("original", {}).get("url")
                    if gif_url:
                        seen_ids.add(gif_id)
                        collected.append({
                            "id": gif_id,
                            "title": item.get("title", ""),
                            "url": gif_url,
                            "author": username_lower,
                        })
                        if len(collected) >= limit:
                            break

            pagination = data.get("pagination", {})
            offset += len(items)
            if offset >= pagination.get("total_count", 0):
                break

    return collected


def extract_frame_base64(gif_path: Path) -> str | None:
    """Extracts the first GIF frame as an in-memory JPEG and encodes it in Base64."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(gif_path),
        "-vf", "scale=256:-1",
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode == 0 and res.stdout:
        return base64.b64encode(res.stdout).decode("utf-8")
    return None


def predict_emoji_with_ai(gif_path: Path, gif_title: str) -> str:
    """Sends a GIF frame and its title to Gemini to pick a matching emoji."""
    if not GEMINI_API_KEY:
        return DEFAULT_EMOJI

    b64_frame = extract_frame_base64(gif_path)
    if not b64_frame:
        return DEFAULT_EMOJI

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    headers = {"x-goog-api-key": GEMINI_API_KEY}  # key in the header, not in the URL

    prompt = (
        f"Analyze this sticker image (title hint: '{gif_title}'). "
        "Reply with EXACTLY ONE standard single Unicode emoji that best matches the emotion, "
        "action, or character (for example: 😂, 😭, 🐱, ❤️, 🔥, 👍, 👀, 🎉, 😡, 🥺, 😎, 🤔, 😴, 💃). "
        "Do NOT output any words, spaces, skin-tone modifiers, or punctuation—ONLY 1 emoji character."
    )

    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_frame}},
            ]
        }],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256},
    }

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=20)
        except requests.RequestException as e:
            print(f"[Gemini] сетевая ошибка: {e}")
            break

        if resp.status_code == 429:  # free-tier rate limit
            time.sleep(5 * (attempt + 1))
            continue
        if resp.status_code != 200:
            print(f"[Gemini] HTTP {resp.status_code}: {resp.text[:300]}")
            break

        data = resp.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            raw_text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError):
            print(f"[Gemini] пустой ответ: {str(data)[:300]}")
            break

        # Strip any stray letters, digits and whitespace
        cleaned = re.sub(r"[a-zA-Zа-яА-Я0-9\s.,!?;:'\"\-_]", "", raw_text)
        if cleaned:
            return cleaned[0]
        break

    return DEFAULT_EMOJI


def convert_gif_to_webm(gif_path: Path, webm_path: Path) -> bool:
    """Converts a GIF to WEBM (VP9) meeting Telegram video sticker requirements (< 256 KB)."""
    scale_filter = (
        "scale='if(gt(iw,ih),512,trunc(oh*a/2)*2)':"
        "'if(gt(iw,ih),trunc(ow/a/2)*2,512)':flags=lanczos,fps=30"
    )

    profiles = [
        {"crf": "30", "b:v": "400k", "maxrate": "450k", "duration": "2.95"},
        {"crf": "38", "b:v": "220k", "maxrate": "260k", "duration": "2.95"},
        {"crf": "45", "b:v": "140k", "maxrate": "170k", "duration": "2.20"},
        {"crf": "52", "b:v": "90k",  "maxrate": "110k", "duration": "1.50"},
    ]

    for profile in profiles:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(gif_path),
            "-t", profile["duration"],
            "-vf", scale_filter,
            "-c:v", "libvpx-vp9",
            "-pix_fmt", "yuva420p",
            "-auto-alt-ref", "0",
            "-b:v", profile["b:v"],
            "-maxrate", profile["maxrate"],
            "-bufsize", "500k",
            "-crf", profile["crf"],
            "-an",
            str(webm_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and webm_path.exists() and webm_path.stat().st_size <= MAX_FILE_SIZE_BYTES:
            return True

    return False


def create_or_add_sticker(
    user_id: int,
    pack_name: str,
    pack_title: str,
    webm_path: Path,
    emoji: str,
    is_first: bool,
    retries: int = 3,
) -> tuple[bool, str]:
    """Creates the sticker pack or adds a sticker to it.
    On an emoji error retries with DEFAULT_EMOJI; on a Telegram flood limit waits and retries."""
    sticker_obj = {
        "sticker": "attach://sticker_file",
        "format": "video",
        "emoji_list": [emoji],
    }

    with open(webm_path, "rb") as f:
        files = {"sticker_file": ("sticker.webm", f, "video/webm")}
        if is_first:
            data = {
                "user_id": user_id,
                "name": pack_name,
                "title": pack_title,
                "stickers": json.dumps([sticker_obj]),
                "sticker_format": "video",
            }
            resp = tg_request("createNewStickerSet", data=data, files=files, timeout=30)
        else:
            data = {
                "user_id": user_id,
                "name": pack_name,
                "sticker": json.dumps(sticker_obj),
            }
            resp = tg_request("addStickerToSet", data=data, files=files, timeout=30)

    if resp.get("ok"):
        return True, ""

    desc = resp.get("description", "Неизвестная ошибка")

    # Telegram flood limit: wait as long as requested, then retry
    if resp.get("error_code") == 429 and retries > 0:
        wait = int(resp.get("parameters", {}).get("retry_after", 5))
        print(f"Telegram просит подождать {wait} c...")
        time.sleep(min(wait, 60) + 1)
        return create_or_add_sticker(user_id, pack_name, pack_title, webm_path, emoji, is_first, retries - 1)

    # If Telegram rejected a rare emoji character, retry with DEFAULT_EMOJI
    if "EMOJI" in desc.upper() and emoji != DEFAULT_EMOJI:
        return create_or_add_sticker(user_id, pack_name, pack_title, webm_path, DEFAULT_EMOJI, is_first, retries)

    return False, desc


# ============ SHARED PACK BUILDER (single-author and mix modes) ============

def build_sticker_pack(
    chat_id: int,
    user_id: int,
    status_msg_id: int | None,
    gifs: list[dict],
    pack_name: str,
    pack_title: str,
    label: str,
) -> tuple[int, Counter]:
    """Downloads GIFs, picks emojis, converts them and uploads them to the pack.
    Returns (number added, number added per author)."""
    total = len(gifs)
    added_count = 0
    added_by = Counter()
    last_emoji = DEFAULT_EMOJI

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)

        for idx, gif in enumerate(gifs, start=1):
            gif_file = tmp_path / f"{gif['id']}.gif"
            webm_file = tmp_path / f"{gif['id']}.webm"

            if idx == 1 or idx % 3 == 0 or idx == total:
                edit_message(
                    chat_id,
                    status_msg_id,
                    f"⏳ Обработка гифок {label}: <b>{idx}/{total}</b>\n"
                    f"🤖 Последний подобранный эмодзи: {last_emoji}\n"
                    f"✅ Успешно добавлено в пак: <b>{added_count}</b>",
                )

            try:
                r = requests.get(gif["url"], timeout=25)
                r.raise_for_status()
                gif_file.write_bytes(r.content)
            except Exception as e:
                print(f"[{idx}/{total}] Ошибка скачивания {gif['id']}: {e}")
                continue

            # 1. Pick an emoji with the AI model from the frame and title
            chosen_emoji = predict_emoji_with_ai(gif_file, gif.get("title", ""))
            last_emoji = chosen_emoji

            # 2. Convert to WEBM
            if not convert_gif_to_webm(gif_file, webm_file):
                print(f"[{idx}/{total}] Пропуск {gif['id']} (не удалось сжать до 256 КБ)")
                continue

            # 3. Upload to Telegram
            ok, err = create_or_add_sticker(
                user_id=user_id,
                pack_name=pack_name,
                pack_title=pack_title,
                webm_path=webm_file,
                emoji=chosen_emoji,
                is_first=(added_count == 0),
            )
            if ok:
                added_count += 1
                added_by[gif.get("author", "")] += 1
                size_kb = webm_file.stat().st_size / 1024
                print(f"[{idx}/{total}] {gif['id']} (@{gif.get('author', '?')}) -> ОК ({size_kb:.1f} КБ) | Эмодзи: {chosen_emoji}")
            else:
                print(f"[{idx}/{total}] Ошибка Telegram API: {err}")

            gif_file.unlink(missing_ok=True)
            webm_file.unlink(missing_ok=True)

    return added_count, added_by


def finish_pack(
    chat_id: int,
    status_msg_id: int | None,
    pack_name: str,
    label: str,
    added_count: int,
    total: int,
    extra_lines: list[str] | None = None,
):
    """Final message with the pack link (or an error)."""
    if added_count <= 0:
        edit_message(
            chat_id,
            status_msg_id,
            "❌ Не удалось добавить ни одного стикера. Проверь консоль на наличие ошибок.",
        )
        return

    pack_url = f"https://t.me/addstickers/{pack_name}"
    lines = [
        "🎉 <b>Стикерпак готов!</b>",
        f"Загружено стикеров: <b>{added_count} из {total}</b>",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    lines.append("")
    lines.append(f"👉 <a href='{pack_url}'>Добавить стикерпак {label}</a>")
    lines.append("")
    lines.append("<i>Можешь отправить мне следующий запрос!</i>")
    edit_message(chat_id, status_msg_id, "\n".join(lines))

    # Preview comes from the NEW pack so tapping the sticker opens that pack
    pack_info = tg_request("getStickerSet", {"name": pack_name})
    if pack_info.get("ok") and pack_info["result"].get("stickers"):
        first_file_id = pack_info["result"]["stickers"][0]["file_id"]
        tg_request("sendSticker", {"chat_id": chat_id, "sticker": first_file_id})


# ============ SINGLE-AUTHOR MODE: "pusheen 20" ============

def process_user_request(chat_id: int, user_id: int, raw_text: str, bot_username: str):
    parts = raw_text.strip().split()
    giphy_user = parts[0].lstrip("@")
    safe_user = html.escape(giphy_user)

    limit = DEFAULT_LIMIT
    if len(parts) > 1 and parts[1].isdigit():
        limit = min(max(1, int(parts[1])), MAX_STICKERS_PER_PACK)

    status_msg_id = send_message(
        chat_id, f"🔍 Ищу гифки автора <b>@{safe_user}</b> на GIPHY (лимит: {limit} шт.)..."
    )

    try:
        gifs = fetch_user_gifs(giphy_user, limit=limit)
    except Exception as e:
        edit_message(chat_id, status_msg_id, f"❌ Ошибка при запросе к GIPHY API: {html.escape(str(e))}")
        return

    if not gifs:
        edit_message(
            chat_id,
            status_msg_id,
            f"😔 У пользователя <b>@{safe_user}</b> не найдено публичных гифок на GIPHY.\n"
            f"Попробуй отправить другой никнейм.",
        )
        return

    short_ts = f"_{int(time.time()) % 10000}"
    pack_name = sanitize_pack_name(giphy_user, bot_username, unique_suffix=short_ts)
    pack_title = make_pack_title(f"{giphy_user} (GIPHY)", bot_username)

    edit_message(
        chat_id,
        status_msg_id,
        f"🎬 Найдено гифок: <b>{len(gifs)}</b>.\nНачинаю ИИ-анализ эмодзи и сборку стикерпака...",
    )

    added_count, _ = build_sticker_pack(
        chat_id, user_id, status_msg_id, gifs, pack_name, pack_title, label=f"<b>@{safe_user}</b>"
    )
    finish_pack(chat_id, status_msg_id, pack_name, safe_user, added_count, len(gifs))


# ============ GIPHY AUTHOR MIX: "/giphymix pusheen nyan_cat giphy 60" ============

GIPHY_MIX_USAGE = (
    "🧩 <b>Объединение авторов в один стикерпак</b>\n\n"
    "Формат: <code>/giphymix автор1 автор2 автор3 [лимит]</code>\n"
    "Пример: <code>/giphymix pusheen nyan_cat giphy 60</code>\n\n"
    f"• авторов: от 2 до {MAX_MERGE_AUTHORS} (через пробел или запятую)\n"
    f"• лимит — общее число стикеров в паке (по умолчанию {DEFAULT_LIMIT}, максимум {MAX_STICKERS_PER_PACK})\n"
    "• гифки берутся от авторов по очереди, поэтому все представлены поровну; "
    "если у кого-то гифок меньше, остальные добирают недостающее\n"
    "• если ник состоит только из цифр, пиши его с @, чтобы он не принялся за лимит"
)


def parse_giphy_mix_args(raw: str) -> tuple[list[str], int]:
    """Parses 'pusheen, nyan_cat giphy 60' -> (['pusheen','nyan_cat','giphy'], 60)."""
    tokens = [t for t in re.split(r"[,\s]+", raw.strip()) if t]
    total = DEFAULT_LIMIT
    if tokens and tokens[-1].isdigit():
        total = min(max(1, int(tokens.pop())), MAX_STICKERS_PER_PACK)

    authors: list[str] = []
    for t in tokens:
        name = t.lstrip("@").lower()
        if name and name not in authors:  # remove duplicates
            authors.append(name)
    return authors, total


def merge_round_robin(per_author: dict[str, list[dict]], total: int) -> list[dict]:
    """Takes one GIF from each author in turn (round-robin) until `total` is reached.
    Duplicates (the same GIF under several authors) are skipped."""
    queues = [list(gifs) for gifs in per_author.values()]
    merged: list[dict] = []
    seen_ids: set[str] = set()

    while len(merged) < total and any(queues):
        for q in queues:
            while q:
                gif = q.pop(0)
                if gif["id"] not in seen_ids:
                    seen_ids.add(gif["id"])
                    merged.append(gif)
                    break
            if len(merged) >= total:
                break
    return merged


def process_giphy_mix_request(chat_id: int, user_id: int, raw_args: str, bot_username: str):
    authors, total_limit = parse_giphy_mix_args(raw_args)

    if len(authors) < 2:
        send_message(chat_id, GIPHY_MIX_USAGE)
        return
    if len(authors) > MAX_MERGE_AUTHORS:
        send_message(chat_id, f"😅 Слишком много авторов: максимум {MAX_MERGE_AUTHORS}.\n\n{GIPHY_MIX_USAGE}")
        return

    safe_authors = [html.escape(a) for a in authors]
    status_msg_id = send_message(
        chat_id,
        f"🧩 Собираю микс из {len(authors)} авторов: "
        f"{', '.join('@' + a for a in safe_authors)}\n(лимит: {total_limit} шт.)",
    )

    # 1. Fetch each author's GIFs
    per_author: dict[str, list[dict]] = {}
    not_found: list[str] = []

    for i, author in enumerate(authors, start=1):
        edit_message(
            chat_id,
            status_msg_id,
            f"🔍 Ищу гифки на GIPHY: <b>{i}/{len(authors)}</b> — @{html.escape(author)}...",
        )
        try:
            found = fetch_user_gifs(author, limit=total_limit)
        except Exception as e:
            print(f"Ошибка GIPHY для @{author}: {e}")
            found = []

        if found:
            per_author[author] = found
        else:
            not_found.append(author)

    if not per_author:
        edit_message(
            chat_id,
            status_msg_id,
            "😔 Ни у одного из авторов не нашлось публичных гифок. Проверь никнеймы.",
        )
        return

    # 2. Interleave round-robin and cut to the overall limit
    gifs = merge_round_robin(per_author, total_limit)

    short_ts = f"_{int(time.time()) % 10000}"
    pack_name = sanitize_pack_name("mix", bot_username, unique_suffix=short_ts)
    pack_title = make_pack_title(f"Mix: {' + '.join(authors)} (GIPHY)", bot_username)

    edit_message(
        chat_id,
        status_msg_id,
        f"🎬 Отобрано гифок: <b>{len(gifs)}</b> от {len(per_author)} авт.\n"
        f"Начинаю ИИ-анализ эмодзи и сборку стикерпака...",
    )

    # 3. Build the pack
    added_count, added_by = build_sticker_pack(
        chat_id, user_id, status_msg_id, gifs, pack_name, pack_title, label="<b>микс</b>"
    )

    extra = []
    if added_by:
        breakdown = ", ".join(f"@{html.escape(a)}: {n}" for a, n in added_by.most_common())
        extra.append(f"Состав: {breakdown}")
    if not_found:
        extra.append("Не найдено у: " + ", ".join("@" + html.escape(a) for a in not_found))

    finish_pack(chat_id, status_msg_id, pack_name, "микс", added_count, len(gifs), extra_lines=extra)


# ============ MERGING EXISTING STICKER PACKS: /merge ============

# Active pack-collection sessions: user_id -> {"packs": [...], "ts": last activity time}
merge_sessions: dict[int, dict] = {}

PACK_LINK_RE = re.compile(r"addstickers(?:/|\?set=)([A-Za-z0-9_]+)", re.I)
BARE_PACK_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")

MERGE_INTRO = (
    "🧩 <b>Слияние стикерпаков</b>\n\n"
    "Присылай стикерпаки, которые нужно объединить в один:\n"
    "• ссылкой вида <code>t.me/addstickers/Имя</code>\n"
    "• или любым стикером из нужного пака\n\n"
    "Можно по одному или сразу несколько в одном сообщении.\n"
    "Когда всё добавлено, жми /done (можно с названием: <code>/done Мой микс</code>).\n"
    "Отмена — /cancel.\n\n"
    f"Лимит — {MAX_STICKERS_PER_PACK} стикеров в паке: если их больше, возьму от каждого пака поровну."
)


def extract_pack_names(text: str) -> list[str]:
    """Extracts sticker pack names from links (t.me/addstickers/Name, tg://addstickers?set=Name)
    or, if there are no links, from standalone words that look like pack names."""
    names = PACK_LINK_RE.findall(text)
    if not names:
        names = [t for t in re.split(r"[,\s]+", text.strip()) if BARE_PACK_NAME_RE.match(t)]

    unique: list[str] = []
    seen: set[str] = set()
    for n in names:
        if n.lower() not in seen:  # pack names are case-insensitive
            seen.add(n.lower())
            unique.append(n)
    return unique


def fetch_sticker_set(name: str) -> dict | None:
    """Fetches an existing sticker pack by name (None if not found)."""
    try:
        res = tg_request("getStickerSet", {"name": name}, timeout=20)
    except requests.RequestException as e:
        print(f"Ошибка getStickerSet для {name}: {e}")
        return None
    return res["result"] if res.get("ok") else None


def get_active_session(user_id: int) -> dict | None:
    session = merge_sessions.get(user_id)
    if session and time.time() - session["ts"] > SESSION_TTL_SECONDS:
        merge_sessions.pop(user_id, None)
        return None
    return session


def add_packs_to_session(chat_id: int, session: dict, names: list[str]):
    lines: list[str] = []
    known = {p["name"].lower() for p in session["packs"]}
    added_any = False

    for name in names:
        safe_name = html.escape(name)
        if name.lower() in known:
            lines.append(f"↩️ <code>{safe_name}</code> — уже добавлен")
            continue

        pack = fetch_sticker_set(name)
        if not pack:
            lines.append(f"❌ <code>{safe_name}</code> — стикерпак не найден")
            continue
        if pack.get("sticker_type", "regular") != "regular":
            lines.append(
                f"⚠️ {html.escape(pack['title'])} — это маски или кастом-эмодзи, "
                f"поддерживаются только обычные стикерпаки"
            )
            continue

        session["packs"].append({
            "name": pack["name"],
            "title": pack["title"],
            "stickers": pack["stickers"],
        })
        known.add(pack["name"].lower())
        added_any = True
        lines.append(f"✅ {html.escape(pack['title'])} — {len(pack['stickers'])} шт.")

    session["ts"] = time.time()
    total = sum(len(p["stickers"]) for p in session["packs"])
    lines.append("")
    lines.append(f"📦 Паков: <b>{len(session['packs'])}</b>, стикеров всего: <b>{total}</b>")
    if added_any:
        lines.append("Присылай ещё или жми /done")
    else:
        lines.append("Если не собираешься сливать паки — отправь /cancel")
    send_message(chat_id, "\n".join(lines))


def start_merge_session(chat_id: int, user_id: int, args: str):
    merge_sessions[user_id] = {"packs": [], "ts": time.time()}
    send_message(chat_id, MERGE_INTRO)
    names = extract_pack_names(args) if args.strip() else []
    if names:
        add_packs_to_session(chat_id, merge_sessions[user_id], names)


def handle_session_message(chat_id: int, session: dict, msg: dict):
    """Message received during pack collection: a sticker or text with links."""
    sticker = msg.get("sticker")
    if sticker:
        set_name = sticker.get("set_name")
        if not set_name:
            send_message(chat_id, "У этого стикера нет стикерпака. Пришли другой стикер или ссылку на пак.")
            return
        names = [set_name]
    else:
        names = extract_pack_names(msg.get("text", ""))
        if not names:
            send_message(
                chat_id,
                "Не вижу ссылки на стикерпак. Пришли ссылку вида <code>t.me/addstickers/Имя</code> "
                "или любой стикер из нужного пака.\n/done — собрать, /cancel — отмена.",
            )
            return
    add_packs_to_session(chat_id, session, names)


def fair_quotas(sizes: list[int], limit: int) -> list[int]:
    """Splits `limit` slots evenly across packs (round-robin); small packs leave the rest to larger ones."""
    quotas = [0] * len(sizes)
    remaining = limit
    while remaining > 0:
        progressed = False
        for i, size in enumerate(sizes):
            if quotas[i] < size and remaining > 0:
                quotas[i] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def select_stickers(packs: list[dict], limit: int) -> tuple[list[dict], int, int]:
    """Selects stickers for the new pack, keeping the pack order.
    Returns (stickers, number over the limit, number of duplicates skipped)."""
    seen: set[str] = set()
    duplicates = 0
    per_pack: list[list[dict]] = []

    for p in packs:
        items = []
        for st in p["stickers"]:
            uid = st.get("file_unique_id") or st["file_id"]
            if uid in seen:
                duplicates += 1
                continue
            seen.add(uid)
            items.append({**st, "_src": p["title"]})
        per_pack.append(items)

    total = sum(len(items) for items in per_pack)
    if total <= limit:
        return [st for items in per_pack for st in items], 0, duplicates

    quotas = fair_quotas([len(items) for items in per_pack], limit)
    selected = [st for items, q in zip(per_pack, quotas) for st in items[:q]]
    return selected, total - len(selected), duplicates


def sticker_to_input(st: dict) -> dict:
    """Builds an InputSticker from an existing sticker: the file_id is reused without re-uploading."""
    if st.get("is_animated"):
        fmt = "animated"
    elif st.get("is_video"):
        fmt = "video"
    else:
        fmt = "static"
    return {
        "sticker": st["file_id"],
        "format": fmt,
        "emoji_list": [st.get("emoji") or DEFAULT_EMOJI],
    }


def tg_request_retry(method: str, data: dict, retries: int = 3) -> dict:
    """Telegram request that waits and retries on a flood limit (429)."""
    resp = tg_request(method, data=data, timeout=30)
    if resp.get("error_code") == 429 and retries > 0:
        wait = int(resp.get("parameters", {}).get("retry_after", 5))
        pause = min(wait, 60) + 1
        print(f"Telegram просит подождать {wait} c...")
        flood_stats["wait"] += pause
        time.sleep(pause)
        return tg_request_retry(method, data, retries - 1)
    return resp


def copy_sticker_to_pack(
    user_id: int, pack_name: str, pack_title: str, st: dict, is_first: bool
) -> tuple[bool, str]:
    obj = sticker_to_input(st)
    if is_first:
        method = "createNewStickerSet"
        data = {"user_id": user_id, "name": pack_name, "title": pack_title, "stickers": json.dumps([obj])}
    else:
        method = "addStickerToSet"
        data = {"user_id": user_id, "name": pack_name, "sticker": json.dumps(obj)}

    resp = tg_request_retry(method, data)
    if resp.get("ok"):
        return True, ""

    desc = resp.get("description", "Неизвестная ошибка")
    # If Telegram rejected the emoji, retry with the fallback
    if "EMOJI" in desc.upper() and obj["emoji_list"] != [DEFAULT_EMOJI]:
        return copy_sticker_to_pack(user_id, pack_name, pack_title, {**st, "emoji": DEFAULT_EMOJI}, is_first)
    return False, desc


def create_pack_batch(
    user_id: int, pack_name: str, pack_title: str, stickers: list[dict]
) -> tuple[bool, str]:
    """Creates the pack with a batch of up to 50 stickers in ONE request instead of 50 separate ones."""
    data = {
        "user_id": user_id,
        "name": pack_name,
        "title": pack_title,
        "stickers": json.dumps([sticker_to_input(st) for st in stickers]),
    }
    try:
        resp = tg_request_retry("createNewStickerSet", data)
    except requests.RequestException as e:
        # The response may have been lost although the pack was created - check
        if fetch_sticker_set(pack_name):
            return True, ""
        return False, str(e)

    if resp.get("ok"):
        return True, ""
    return False, resp.get("description", "Неизвестная ошибка")


def make_merged_pack_name(bot_username: str) -> str:
    return f"mix_{int(time.time())}_{secrets.token_hex(3)}_by_{bot_username}"


def process_merge_done(chat_id: int, user_id: int, title_arg: str, bot_username: str):
    session = get_active_session(user_id)
    if not session or len(session["packs"]) < 2:
        have = len(session["packs"]) if session else 0
        send_message(
            chat_id,
            f"Для слияния нужно минимум 2 стикерпака (сейчас: {have}).\n"
            f"Начни командой /merge и пришли ссылки на паки или стикеры из них.",
        )
        return

    packs = session["packs"]
    selected, dropped, duplicates = select_stickers(packs, MAX_STICKERS_PER_PACK)
    total = len(selected)

    pack_name = make_merged_pack_name(bot_username)
    default_title = "Mix: " + " + ".join(p["title"] for p in packs)
    pack_title = (title_arg.strip() or default_title)[:64]

    status_msg_id = send_message(
        chat_id, f"🧩 Собираю один пак из <b>{len(packs)}</b> стикерпаков (стикеров: <b>{total}</b>)..."
    )

    started = time.perf_counter()
    flood_before = flood_stats["wait"]

    added_count = 0
    added_by: Counter = Counter()
    failed = 0

    # 1. Fast path: the first (up to) 50 stickers are created with the pack in one request.
    #    For packs of up to 50 stickers, that is all it takes.
    pending = selected
    batch = selected[:CREATE_BATCH_SIZE]
    ok, err = create_pack_batch(user_id, pack_name, pack_title, batch)
    if ok:
        added_count = len(batch)
        for st in batch:
            added_by[st["_src"]] += 1
        pending = selected[len(batch):]
        print(f"Пак создан одним запросом: {len(batch)} стикеров")
    else:
        # At least one sticker in the batch was rejected - go one by one to skip only the bad ones
        print(f"Пакетное создание не удалось ({err}) — перехожу на поштучное добавление")

    # 2. Remaining stickers (beyond 50) are added one by one:
    #    Telegram has no batch add, and sticker order matters, so no parallelism.
    last_edit = time.monotonic()
    for st in pending:
        now = time.monotonic()
        if now - last_edit >= PROGRESS_EDIT_INTERVAL:
            edit_message(
                chat_id,
                status_msg_id,
                f"⏳ Копирую стикеры: <b>{added_count + failed}/{total}</b>\n"
                f"✅ Добавлено в пак: <b>{added_count}</b>",
            )
            last_edit = now

        try:
            ok, err = copy_sticker_to_pack(user_id, pack_name, pack_title, st, is_first=(added_count == 0))
        except requests.RequestException as e:
            ok, err = False, str(e)

        if ok:
            added_count += 1
            added_by[st["_src"]] += 1
        else:
            failed += 1
            print(f"Ошибка Telegram API для {st.get('file_unique_id')}: {err}")

    elapsed = time.perf_counter() - started
    waited = flood_stats["wait"] - flood_before
    print(f"⏱ Слияние заняло {elapsed:.1f} с, из них ожидание лимитов Telegram: {waited:.0f} с")

    merge_sessions.pop(user_id, None)

    extra = []
    if added_by:
        extra.append("Состав: " + ", ".join(f"{html.escape(t)}: {n}" for t, n in added_by.items()))
    if duplicates:
        extra.append(f"Пропущено дубликатов: {duplicates}")
    if dropped:
        extra.append(f"⚠️ Не влезло в лимит {MAX_STICKERS_PER_PACK}: {dropped}")
    if failed:
        extra.append(f"Не удалось скопировать: {failed} (подробности в консоли)")
    wait_note = f" (ожидание лимитов Telegram: {waited:.0f} с)" if waited >= 1 else ""
    extra.append(f"⏱ Заняло {elapsed:.1f} с{wait_note}")

    finish_pack(
        chat_id, status_msg_id, pack_name, html.escape(pack_title), added_count, total,
        extra_lines=extra,
    )


# ============ ENTRY POINT ============

START_TEXT = (
    "👋 <b>Привет!</b>\n\n"
    "🧩 <b>Слияние стикерпаков:</b> /merge — потом присылай ссылки на нужные паки "
    "(или стикеры из них) и жми /done. Из них получится один новый пак.\n\n"
    "🎬 <b>Пак из GIPHY:</b> отправь никнейм автора (например, <code>pusheen</code>), "
    "и я соберу из его гифок видео-стикерпак с ИИ-подбором эмодзи. "
    "Лимит через пробел: <code>pusheen 20</code>\n\n"
    "🎞 <b>Микс авторов GIPHY:</b> <code>/giphymix pusheen nyan_cat giphy 60</code>"
)

CMD_RE = re.compile(r"^/(\w+)(?:@\w+)?(?:\s+(.*))?$", re.S)


def main():
    missing = [
        name for name, value in (("TG_BOT_TOKEN", TG_BOT_TOKEN), ("GIPHY_API_KEY", GIPHY_API_KEY))
        if not value
    ]
    if missing:
        sys.exit(f"Ошибка: не заданы переменные окружения: {', '.join(missing)}")
    if not shutil.which("ffmpeg"):
        sys.exit("Ошибка: ffmpeg не найден в PATH. Установите ffmpeg перед запуском.")
    if not GEMINI_API_KEY:
        print("⚠️ GEMINI_API_KEY не задан — эмодзи будут подставляться по умолчанию.")

    bot_username = get_bot_username()

    # Drop the pending update queue on startup
    tg_request("deleteWebhook", {"drop_pending_updates": True})

    print(f"🤖 Бот @{bot_username} (с ИИ-подбором эмодзи, модель: {GEMINI_MODEL}) запущен!")
    print("Нажми Ctrl+C для остановки.\n")

    offset = 0
    while True:
        try:
            updates = tg_request("getUpdates", {"offset": offset, "timeout": 30}, timeout=35)
            if not updates.get("ok"):
                time.sleep(2)
                continue

            for item in updates.get("result", []):
                offset = item["update_id"] + 1
                msg = item.get("message")
                if not msg:
                    continue

                chat_id = msg["chat"]["id"]
                user_id = msg["from"]["id"]
                text = (msg.get("text") or "").strip()
                session = get_active_session(user_id)

                cmd_match = CMD_RE.match(text) if text else None
                if cmd_match:
                    cmd = cmd_match.group(1).lower()
                    args = (cmd_match.group(2) or "").strip()

                    if cmd in ("start", "help"):
                        send_message(chat_id, START_TEXT)
                    elif cmd in ("merge", "mix"):
                        print(f"\n🧩 Слияние паков: пользователь {user_id}")
                        start_merge_session(chat_id, user_id, args)
                    elif cmd == "done":
                        process_merge_done(chat_id, user_id, args, bot_username)
                    elif cmd == "cancel":
                        if merge_sessions.pop(user_id, None) is not None:
                            send_message(chat_id, "Отменено. Можешь начать заново через /merge.")
                        else:
                            send_message(chat_id, "Сейчас нечего отменять.")
                    elif cmd == "giphymix":
                        print(f"\n🎞 GIPHY-микс от пользователя {user_id}: {args}")
                        process_giphy_mix_request(chat_id, user_id, args, bot_username)
                    else:
                        send_message(chat_id, "Не знаю такую команду. Список возможностей — /help")

                elif session and (msg.get("sticker") or text):
                    handle_session_message(chat_id, session, msg)

                elif text:
                    print(f"\n📩 Запрос от пользователя {user_id}: {text}")
                    process_user_request(chat_id, user_id, text, bot_username)

        except KeyboardInterrupt:
            print("\nБот остановлен.")
            break
        except Exception as e:
            print(f"Ошибка в цикле опроса: {e}")
            time.sleep(3)


if __name__ == "__main__":
    main()