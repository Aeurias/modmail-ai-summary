# AI summaries for Modmail

AI ticket summaries for [Modmail](https://github.com/modmail-dev/modmail) bots. Tested on modmail-dev v4.2.1.

When a ticket closes, the plugin posts a short AI summary to the Modmail log channel. Staff can also summarise an open ticket on demand.

## Features

- Automatic summary in the log channel on every ticket close
- `?summary` (aliases `?sum`, `?tldr`) in an open ticket, with an optional focus question
- One short paragraph by default; structured bullets optional
- Uses the full saved ticket log, so long tickets keep their beginning
- Includes user messages and every staff reply type (plain, `?reply`, `?preply`, anonymous, snippets); anonymous staff names are masked
- Internal notes, staff-side internal records and `?` commands are excluded
- Trivial tickets are skipped automatically (configurable)
- `?summarymodel` shows or switches the AI model live (Admin)

## Setup

1. Put `ai_summary.py` and `requirements.txt` in `plugins/@local/ai_summary/` in the bot's folder.
2. Add your API key to the server-root `.env` (see Configuration). Never commit a filled-in `.env`.
3. Restart the bot through the panel.
4. In Discord, run `?plugin add @local/ai_summary`. This installs the `openai` package and loads the plugin.

## Configuration

In the server-root `.env`:

| Variable | Required | Default | Notes |
| --- | --- | --- | --- |
| `AI_API_KEY` | Yes | — | AI provider key (`TOKENROUTER_API_KEY` also accepted) |
| `AI_BASE_URL` | No | `https://api.tokenrouter.com/v1` | Any OpenAI-compatible provider |
| `AI_MODEL` | No | `deepseek/deepseek-v4.1-flash-1214-free` | TokenRouter free tier model |
| `AI_SUMMARY_STYLE` | No | `paragraph` | `paragraph` or `bullets` |
| `AI_MIN_MESSAGES` | No | `3` | Skip automatic summaries below this many messages |
| `AI_INCLUDE_INTERNAL_NOTES` | No | `false` | Only enable if internal notes may be sent to the AI provider |
| `SUMMARY_CHANNEL_ID` | No | Modmail log channel | Dedicated summaries channel |

## Privacy

Ticket transcripts (user DMs and staff replies) are sent to the configured AI provider. Internal staff notes are excluded unless you opt in. Consider mentioning AI summaries in your server's privacy information.

## Licence

EUPL-1.2. See `LICENSE`.
