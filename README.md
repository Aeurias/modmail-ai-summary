# AI summaries for Modmail

AI ticket summaries for [Modmail](https://github.com/modmail-dev/modmail) bots. Tested on modmail-dev v4.2.1.

When a ticket closes, the plugin adds a short AI summary to Modmail's normal closure message in the log channel. Staff can also summarise an open ticket on demand.

## Features

- Automatic summaries merged into the closure message (or posted separately if you prefer)
- `?summary` (aliases `?sum`, `?tldr`) in an open ticket, with an optional focus question
- Bullet summaries by default; short paragraphs optional
- Uses the full saved ticket log, so long tickets keep their beginning
- Includes user messages and every staff reply type (plain, `?reply`, `?preply`, anonymous, snippets)
- Internal notes, staff-side internal records and `?` commands are excluded
- Multiple API keys rotate automatically, with a backup provider if the first one is limited or fails (you can configure either or both providers)
- Secrets in tickets are hidden before anything is sent to the AI
- Long tickets are shortened safely, keeping the start and the end
- `?summarystatus` shows provider health (Supporter and above, no keys shown)
- `?summarymodel` shows or switches the AI model live (Admin)
- Manual summaries have a short cooldown, so the monthly quota lasts longer

## Setup

1. Put `ai_summary.py` and `requirements.txt` in `plugins/@local/ai_summary/` in the bot's folder.
2. Copy `.env.example` to the server-root `.env` and add your API key. Never commit a filled-in `.env`.
3. Restart the bot through the panel.
4. In Discord, run `?plugin add @local/ai_summary`. This installs the `openai` package and loads the plugin.

## Configuration

All settings live in the server-root `.env`. Keys are optional unless marked required. See `.env.example` for a ready-to-copy list.

| Variable | Required | Default | Notes |
| --- | --- | --- | --- |
| `AI_API_KEY` / `AI_API_KEYS` | Yes | — | One key, or several separated by commas (`TOKENROUTER_API_KEY` also accepted) |
| `AI_BASE_URL` | No | `https://api.tokenrouter.com/v1` | Any OpenAI-compatible provider |
| `AI_MODEL` | No | `deepseek/deepseek-v4.1-flash-1214-free` | TokenRouter free tier model |
| `AI_FALLBACK_API_KEY` / `AI_FALLBACK_API_KEYS` | No | — | Backup provider keys, comma-separated if needed |
| `AI_FALLBACK_BASE_URL` | No | Primary base URL | Backup provider address |
| `AI_FALLBACK_MODEL` | No | Primary model | Backup provider model |
| `AI_SUMMARY_STYLE` | No | `bullets` | `bullets` or `paragraph` |
| `AI_MERGE_INTO_CLOSURE` | No | `true` | Add the summary to Modmail's closure message |
| `AI_FALLBACK_TO_STANDALONE` | No | `true` | Post its own embed if the closure message cannot be edited |
| `AI_DB_RETRY` | No | `true` | Retry once from the saved log after a failed automatic summary |
| `AI_MIN_MESSAGES` | No | `0` | Skip automatic summaries below this many messages |
| `AI_INCLUDE_INTERNAL_NOTES` | No | `false` | Only enable if internal notes may be sent to the AI provider |
| `AI_MASK_ANONYMOUS_AUTHORS` | No | `false` | Mask anonymous-reply authors in the transcript sent to the AI |
| `SUMMARY_CHANNEL_ID` | No | Modmail log channel | Dedicated summaries channel (separate-embed mode only) |
| `AI_MAX_MESSAGES` | No | `200` | Most messages sent to the AI; the middle is left out |
| `AI_MAX_CHARS` | No | `30000` | Most characters sent to the AI; the middle is left out |
| `AI_REDACT_SECRETS` | No | `true` | Hide obvious API keys and passwords before sending |
| `AI_KEY_COOLDOWN_SECONDS` | No | `60` | Rest a key this long after a per-minute limit |
| `AI_MANUAL_COOLDOWN_SECONDS` | No | `30` | Wait between manual `?summary` calls in one thread |
| `AI_CLOSURE_SEARCH_ATTEMPTS` | No | `3` | Tries to find the closure message before posting separately |
| `AI_CLOSURE_SEARCH_DELAY_SECONDS` | No | `4` | Wait between closure-message searches |
| `AI_STATE_PATH` | No | `state.json` beside the plugin | Remembers exhausted monthly quotas across restarts; a relative value is taken from the bot's working directory, so use an absolute path if that matters |

## Privacy

Ticket transcripts (user DMs and staff replies) are sent to the configured AI provider. Internal staff notes are excluded unless you opt in. Obvious secrets are hidden before sending. Consider mentioning AI summaries in your server's privacy information.

## Tests

Stubbed-provider regression tests live in `tests/test_ai_summary.py`. They need no API keys, Discord, or network access:

```
python tests/test_ai_summary.py
```

## Licence

EUPL-1.2. See `LICENSE`.
