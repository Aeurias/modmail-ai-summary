# Copyright (c) 2026 Nadeshiko
# Licensed under the EUPL.
# SPDX-License-Identifier: EUPL-1.2
#
# File map, top to bottom:
#   1. Settings helpers and key fingerprinting
#   2. Provider and per-key state (_Provider, _KeyState)
#   3. The AISummary cog:
#      - persisted monthly-quota memory
#      - transcript building (database log, then cache, then channel history)
#      - calling a provider, rotating keys and falling over on limits
#      - finding Modmail's closure log and merging the summary into it
#      - the ?summary, ?summarymodel and ?summarystatus commands

import asyncio
import logging
import os
import re
import time

import discord
from discord.ext import commands
from openai import APIStatusError, AsyncOpenAI, RateLimitError

from core import checks
from core.models import PermissionLevel

DEFAULT_BASE_URL = "https://api.tokenrouter.com/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214-free"

logger = logging.getLogger(__name__)

ROLE_GUIDANCE = (
    "Transcript lines are tagged [User] or [Staff]. The [User] is always the ticket "
    "opener and [Staff] are moderators; attribute statements accordingly and never "
    "swap their roles. "
)

SYSTEM_PROMPT_BULLETS = (
    "You are a Discord server moderation assistant summarizing a Modmail support ticket. "
    + ROLE_GUIDANCE
    + "Write a concise, objective summary in bullet points covering:\n"
    "- **Issue / Request:** Why the user opened the ticket.\n"
    "- **Key Details:** Important context, IDs, or evidence mentioned.\n"
    "- **Outcome / Status:** How it was resolved or what was left pending.\n"
    "- **Moderators Involved:** List the usernames of all moderators who participated in the ticket. "
    "Use their names from the transcript and do not include the ticket opener. "
    "Do not use 'Anonymous' if a moderator's username is available.\n"
    "Keep it brief, accurate, and do not invent details not present in the transcript."
)

SYSTEM_PROMPT_PARAGRAPH = (
    "You are a Discord server moderation assistant summarizing a Modmail support ticket. "
    + ROLE_GUIDANCE
    + "Write a single short paragraph (2-4 sentences, no bullets or headings) covering "
    "why the user opened the ticket, the key details or evidence mentioned, and how it "
    "was resolved or what was left pending. Keep it brief and accurate, and do not "
    "invent details not present in the transcript."
)


def _env_bool(name, default=False):
    value = os.getenv(name)

    if value is None:
        return default

    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name, default):
    try:
        return max(0, int(os.getenv(name) or default))
    except ValueError:
        return default


def _split_keys(value):
    """Split a comma-separated key list, dropping blanks and padding."""
    if not value:
        return []

    return [part.strip() for part in str(value).split(",") if part.strip()]


def _error_text(exc):
    parts = [str(exc)]

    body = getattr(exc, "body", None)

    if body:
        parts.append(str(body))

    message = getattr(exc, "message", None)

    if message:
        parts.append(str(message))

    return " ".join(parts).lower()


def _is_monthly_quota_error(exc):
    text = _error_text(exc)
    return "monthly_quota" in text or "monthly quota" in text


# Plain secrets (API keys, tokens, passwords) redacted before a transcript
# leaves the server. Internal notes stay excluded by default either way.
_SECRET_PATTERNS = (
    re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{8,}|[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\."
        r"[A-Za-z0-9_-]{10,})\b"
    ),
    re.compile(
        r"(?i)\b(api[_-]?key|token|secret|password|passwd)\s*[:=]\s*\S+"
    ),
    re.compile(
        r"mfa\.[A-Za-z0-9_-]{20,}|MT[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{6,}\."
        r"[A-Za-z0-9_-]{20,}"
    ),
)


def _redact_secrets(text):
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)

    return text


def _monotonic():
    return time.monotonic()


def _now_ts():
    return time.time()


def _key_fp(key):
    """Short, non-reversible label for a key in logs and status output.

    Uses the first 8 and last 4 characters so two keys that merely share
    a suffix do not collide in logs or in the saved quota state.
    """
    if key:
        return f"{key[:8]}…{key[-4:]}"

    return "none"


class _KeyState:
    """Per-key health: cooldown, monthly-quota latch, errors and call count."""

    __slots__ = ("key", "client", "cooldown_until", "quota_until", "last_error", "calls")

    def __init__(self, key, base_url):
        self.key = key
        self.client = AsyncOpenAI(api_key=key, base_url=base_url) if key else None
        self.cooldown_until = 0.0
        self.quota_until = 0.0
        self.last_error = ""
        self.calls = 0


class _Provider:
    """One OpenAI-compatible endpoint with its own rotated key list."""

    __slots__ = (
        "label",
        "base_url",
        "model",
        "key_count",
        "keys",
        "states",
        "cursor",
    )

    def __init__(self, label, keys, base_url, model):
        self.label = label
        self.base_url = base_url
        self.model = model
        self.key_count = len(keys)
        self.keys = list(keys)
        self.states = [_KeyState(key, base_url) for key in self.keys]
        self.cursor = 0

    @property
    def configured(self):
        """True when at least one key produced a usable client."""
        return any(state.client is not None for state in self.states)

    @property
    def first_client(self):
        """The first key's client, kept for simple availability checks."""
        return self.states[0].client if self.states else None


class AISummary(commands.Cog):
    def __init__(self, bot):
        self.bot = bot

        primary_keys = _split_keys(os.getenv("AI_API_KEYS"))
        primary_keys = primary_keys or _split_keys(
            os.getenv("AI_API_KEY") or os.getenv("TOKENROUTER_API_KEY")
        )
        self.primary_keys = primary_keys

        fallback_keys = _split_keys(os.getenv("AI_FALLBACK_API_KEYS"))
        fallback_keys = fallback_keys or _split_keys(os.getenv("AI_FALLBACK_API_KEY"))

        self.base_url = os.getenv("AI_BASE_URL", DEFAULT_BASE_URL)
        self.model = os.getenv("AI_MODEL", DEFAULT_MODEL)
        fallback_base_url = os.getenv("AI_FALLBACK_BASE_URL", self.base_url)
        fallback_model = os.getenv("AI_FALLBACK_MODEL", self.model)

        self.providers = []

        primary = _Provider("primary", primary_keys, self.base_url, self.model)
        self.primary_provider = primary

        if primary.configured:
            self.providers.append(primary)

        if fallback_keys:
            fallback = _Provider(
                "fallback", fallback_keys, fallback_base_url, fallback_model
            )
            self.fallback_provider = fallback

            if fallback.configured:
                self.providers.append(fallback)
        else:
            self.fallback_provider = None

        # True in the old single-client sense: the primary provider has
        # at least one usable key. Availability checks use `configured`,
        # which is true when any provider (primary or fallback) is set up,
        # so a fallback-only configuration still works.
        self._primary_client = primary.first_client

        # Per-key cooldown on a per-minute 429, and a persisted monthly
        # latch so a restart does not waste a call re-proving exhaustion.
        self.key_cooldown_seconds = _env_int("AI_KEY_COOLDOWN_SECONDS", 60)
        # A relative AI_STATE_PATH is taken from the bot's working
        # directory; the default sits beside this plugin file.
        configured_path = os.getenv("AI_STATE_PATH")

        if configured_path:
            self.state_path = configured_path
        else:
            self.state_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "state.json"
            )
        self._load_state()

        # Duplicate close guard and manual summary cooldown.
        self._inflight_threads: set[int] = set()
        self.manual_cooldown_seconds = _env_int("AI_MANUAL_COOLDOWN_SECONDS", 30)
        self._manual_last: dict[int, float] = {}

        # Transcript caps sent to the provider (start and end kept).
        self.max_messages = _env_int("AI_MAX_MESSAGES", 200)
        self.max_chars = _env_int("AI_MAX_CHARS", 30000)
        self.redact_secrets = _env_bool("AI_REDACT_SECRETS", True)

        # Brief retries while looking for Modmail's closure log.
        self.closure_search_attempts = _env_int("AI_CLOSURE_SEARCH_ATTEMPTS", 3)
        self.closure_search_delay = _env_int("AI_CLOSURE_SEARCH_DELAY_SECONDS", 4)

        # Last successful call details for ?summarystatus (no transcript text).
        self.last_success: dict = {}

        self.summary_channel_id = os.getenv("SUMMARY_CHANNEL_ID")
        # Internal staff notes stay out of external summaries unless the
        # server owner explicitly opts in.
        self.include_internal_notes = _env_bool("AI_INCLUDE_INTERNAL_NOTES")
        # Defaults follow the live customised behaviour; each one stays
        # switchable in `.env` so nothing was deleted outright.
        # Merge the summary into Modmail's closure embed instead of
        # posting a separate embed.
        self.merge_into_closure = _env_bool("AI_MERGE_INTO_CLOSURE", True)
        # If the closure log cannot be found or edited, post the summary
        # as its own embed rather than dropping it.
        self.fallback_to_standalone = _env_bool(
            "AI_FALLBACK_TO_STANDALONE", True
        )
        # Retry a failed automatic summary once with the saved log.
        self.db_retry = _env_bool("AI_DB_RETRY", True)
        # Mask anonymous-reply authors as "Anonymous" in the transcript.
        self.mask_anonymous_authors = _env_bool("AI_MASK_ANONYMOUS_AUTHORS")
        # Automatic summaries skip trivial tickets below this many
        # collected messages; manual ?summary ignores the threshold.
        # Default 0 keeps the current always-summarise behaviour.
        self.min_messages = _env_int("AI_MIN_MESSAGES", 0)

        style = os.getenv("AI_SUMMARY_STYLE", "bullets").strip().lower()
        self.style = style if style in ("paragraph", "bullets") else "bullets"

        self.transcript_cache: dict[int, list[str]] = {}

    @property
    def configured(self):
        """True when at least one usable provider is configured."""
        return bool(self.providers)

    @property
    def client(self):
        """Legacy name for the primary provider's first client."""
        return self._primary_client

    def cog_unload(self):
        self._save_state()

        for provider in self.providers:
            for state in provider.states:
                if state.client:
                    self.bot.loop.create_task(state.client.close())

    # -- persisted quota latch ------------------------------------------

    def _load_state(self):
        try:
            import json

            with open(self.state_path, encoding="utf-8") as fh:
                data = json.load(fh)

            exhausted = data.get("quota_exhausted", {})

            for provider in self.providers:
                for state in provider.states:
                    until = exhausted.get(_key_fp(state.key))

                    if until and until > _now_ts():
                        state.quota_until = float(until)

        except (OSError, ValueError, TypeError, AttributeError):
            # A missing or unreadable state file just means no latch yet.
            pass

    def _save_state(self):
        try:
            import json

            exhausted = {}

            for provider in self.providers:
                for state in provider.states:
                    if state.quota_until > _now_ts():
                        exhausted[_key_fp(state.key)] = state.quota_until

            directory = os.path.dirname(self.state_path)

            if directory:
                os.makedirs(directory, exist_ok=True)

            with open(self.state_path, "w", encoding="utf-8") as fh:
                json.dump({"quota_exhausted": exhausted}, fh)

        except OSError:
            logger.debug("Could not persist AI summary state", exc_info=True)

    def _persist_quota_latch(self):
        """Save the quota latch now, so a restart keeps it."""
        self._save_state()

    def _format_embed_message(self, msg) -> str | None:
        if not msg.embeds:
            return None

        emb = msg.embeds[0]

        if emb.fields:
            return None

        content = (emb.description or "").strip()
        has_attachment = bool((emb.image and emb.image.url) or msg.attachments)

        if not content and not has_attachment:
            return None

        if has_attachment:
            content = f"{content} [Attachment]".strip()

        # Sender and footer, each with a plain fallback when missing.
        if emb.author and emb.author.name:
            sender = emb.author.name
        else:
            sender = "Unknown"

        if emb.footer and emb.footer.text:
            footer = emb.footer.text
        else:
            footer = ""

        if "internal" in footer.lower() and not self.include_internal_notes:
            return None

        # Role from the footer: ticket opener, anonymous staff reply, a
        # named staff reply, or a plain relayed message with no footer.
        if footer.startswith("User ID:"):
            role = "User"
        elif "Anonymous Reply" in footer:
            role = "Staff"
        elif footer:
            role = f"Staff ({footer})"
        else:
            role = "Message"

        return f"[{role}] {sender}: {content}"

    def _format_plain_message(
        self, msg, thread=None
    ) -> str | None:
        if msg.author == self.bot.user:
            return None

        content = (msg.content or "").strip()

        if not content or content.startswith("?"):
            return None

        if msg.attachments:
            content = f"{content} [Attachment]".strip()

        recipient = getattr(thread, "recipient", None)

        if recipient is not None and msg.author.id == recipient.id:
            role = "User"
        else:
            role = "Staff"

        return f"[{role}] {msg.author.display_name}: {content}"

    def _format_message(self, msg, thread=None) -> str | None:
        return self._format_embed_message(msg) or self._format_plain_message(
            msg, thread
        )

    async def _collect_from_history(
        self,
        channel,
        thread=None,
        limit: int = 150,
    ) -> list[str]:
        entries = []

        async for msg in channel.history(limit=limit, oldest_first=True):
            formatted = self._format_message(msg, thread)

            if formatted:
                entries.append(formatted)

        return entries

    async def _collect_from_db(self, channel_id: int) -> list[str]:
        """Primary source: Modmail's saved MongoDB log for this channel."""
        try:
            log_data = await self.bot.api.get_log(channel_id)

        except Exception:
            logger.exception(
                "Failed to retrieve Modmail log for %s",
                channel_id,
            )
            return []

        if not log_data or "messages" not in log_data:
            return []

        entries = []

        for m in log_data["messages"]:
            msg_type = m.get("type", "")

            if msg_type == "system":
                continue

            if msg_type == "internal" and not self.include_internal_notes:
                continue

            author_data = m.get("author") or {}
            author = author_data.get("name", "Unknown")

            role = "Staff" if author_data.get("mod") else "User"

            if msg_type == "internal":
                role = "Internal Note"
            elif msg_type == "anonymous":
                role = "Staff"

                if self.mask_anonymous_authors:
                    role = "Staff (anonymous)"
                    author = "Anonymous"

            content = (m.get("content") or "").strip()

            if m.get("attachments"):
                content = f"{content} [Attachment]".strip()

            if content:
                entries.append(f"[{role}] {author}: {content}")

        return entries

    @staticmethod
    def _staff_names(entries: list[str]) -> list[str]:
        names = []

        for entry in entries:
            if entry.startswith("[Staff"):
                sender = entry.split("]", 1)[-1].split(":", 1)[0].strip()
                sender = sender.split("(", 1)[0].strip()

                if sender and sender not in names:
                    names.append(sender)

        return names

    def _prepare_transcript(self, entries: list[str]) -> str:
        """Cap message count and length (keeping start and end), redact secrets."""
        capped = list(entries)

        if self.max_messages and len(capped) > self.max_messages:
            keep_head = self.max_messages // 2
            keep_tail = self.max_messages - keep_head
            capped = (
                capped[:keep_head]
                + [f"…[{len(entries) - self.max_messages} messages omitted]…"]
                + capped[-keep_tail:]
            )

        text = "\n".join(capped)

        if self.max_chars and len(text) > self.max_chars:
            head = self.max_chars // 2
            tail = self.max_chars - head
            text = text[:head] + "\n…[omitted]…\n" + text[-tail:]

        if self.redact_secrets:
            text = _redact_secrets(text)

        return text

    def _ordered_key_states(self, provider, now=None):
        """Rotate keys and return only the usable ones.

        Cooled-down or quota-latched keys are left out entirely, so an
        empty list means every key is resting and the caller should move
        on to the next provider (or give up) without making a call.
        """
        if not provider.states:
            return []

        now = _monotonic() if now is None else now
        count = len(provider.states)
        ordered = [
            provider.states[(provider.cursor + i) % count] for i in range(count)
        ]
        provider.cursor = (provider.cursor + 1) % count

        usable = [
            s
            for s in ordered
            if s.cooldown_until <= now and s.quota_until <= _now_ts()
        ]

        if usable:
            return usable

        # Every key is resting or quota-latched: nothing to try.
        return []

    # -- calling a provider ----------------------------------------------

    def _build_prompt(self, entries, focus, thread):
        """Assemble the user prompt: roles header, focus, then transcript."""
        transcript = self._prepare_transcript(entries)
        opener = getattr(thread, "recipient", None)
        staff = self._staff_names(entries)

        header = []

        if opener is not None:
            header.append(f"Ticket opener ([User]): {opener}")

        if staff:
            header.append("Staff involved ([Staff]): " + ", ".join(staff))

        parts = header + [f"Thread transcript:\n\n{transcript}"]

        if focus:
            parts.append(f"Specific question/focus from staff: {focus}")

        return "\n\n".join(parts), transcript

    def _system_prompt_and_budget(self):
        """Pick the style prompt and its token budget."""
        if self.style == "paragraph":
            return SYSTEM_PROMPT_PARAGRAPH, 300

        return SYSTEM_PROMPT_BULLETS, 800

    def _record_success(self, provider, state, response, entry_count, char_count, elapsed, total):
        """Note a good call for ?summarystatus and the log; no secrets."""
        state.calls += 1
        state.last_error = ""

        usage = getattr(response, "usage", None)

        if usage is not None:
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            tokens = f"{prompt_tokens}+{completion_tokens}"
        else:
            tokens = "?"

        self.last_success = {
            "provider": provider.label,
            "model": provider.model,
            "key": _key_fp(state.key),
            "messages": entry_count,
            "chars": char_count,
            "tokens": tokens,
            "seconds": round(elapsed, 2),
            "at": int(_now_ts()),
        }
        logger.info(
            "AI summary ok provider=%s model=%s key=%s messages=%s "
            "chars=%s tokens=%s latency=%.2fs total=%.2fs",
            provider.label,
            provider.model,
            _key_fp(state.key),
            entry_count,
            char_count,
            tokens,
            elapsed,
            total,
        )

    async def _try_one_key(self, provider, state, prompt, system_content, max_tokens):
        """Call one key once. Returns the summary text, or None to move on.

        Raises APIStatusError for a non-retryable 4xx, exactly as the old
        inline loop did, so callers keep the same error handling.
        """
        started = _monotonic()

        try:
            response = await state.client.chat.completions.create(
                model=provider.model,
                messages=[
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=max_tokens,
            )
        except RateLimitError as exc:
            state.last_error = _error_text(exc)[:300]
            logger.warning(
                "AI provider %s rate limited (model=%s key=%s): %s",
                provider.label,
                provider.model,
                _key_fp(state.key),
                _error_text(exc),
            )

            if _is_monthly_quota_error(exc):
                state.quota_until = _now_ts() + 30 * 86400
                logger.warning(
                    "AI provider %s key %s monthly quota exhausted; "
                    "skipping that key until it resets",
                    provider.label,
                    _key_fp(state.key),
                )
                self._persist_quota_latch()
            else:
                state.cooldown_until = _monotonic() + self.key_cooldown_seconds

            return None, exc

        except APIStatusError as exc:
            state.last_error = _error_text(exc)[:300]

            if exc.status_code >= 500:
                logger.warning(
                    "AI provider %s failed with status %s; trying the next key",
                    provider.label,
                    exc.status_code,
                )
                state.cooldown_until = _monotonic() + self.key_cooldown_seconds
                return None, exc

            # Any other client error (bad model name, bad key, request
            # rejected) still falls over to the next key and provider.
            # The last error is re-raised at the end if nothing works,
            # so misconfiguration is never silently swallowed.
            logger.warning(
                "AI provider %s failed with status %s; trying the next key",
                provider.label,
                exc.status_code,
            )
            state.cooldown_until = _monotonic() + self.key_cooldown_seconds
            return None, exc

        elapsed = _monotonic() - started
        text = (response.choices[0].message.content or "").strip()
        return (text, elapsed, response), None

    async def _generate_summary(
        self,
        entries: list[str],
        focus: str = None,
        thread=None,
    ) -> str:
        text, _model = await self._generate_summary_with_model(
            entries, focus=focus, thread=thread
        )
        return text

    async def _generate_summary_with_model(
        self,
        entries,
        focus=None,
        thread=None,
    ):
        """Return (summary_text, model_that_made_it).

        Walks every provider and key before giving up, so a 4xx on the
        primary still falls over to the backup provider. The last error
        is re-raised only when nothing worked.
        """
        prompt, transcript = self._build_prompt(entries, focus, thread)
        system_content, max_tokens = self._system_prompt_and_budget()

        last_error = None
        started_all = _monotonic()

        for provider in self.providers:
            for state in self._ordered_key_states(provider):
                result, error = await self._try_one_key(
                    provider, state, prompt, system_content, max_tokens
                )

                if error is not None:
                    last_error = error
                    continue

                text, elapsed, response = result
                self._record_success(
                    provider,
                    state,
                    response,
                    len(entries),
                    len(transcript),
                    elapsed,
                    _monotonic() - started_all,
                )
                return text, provider.model

        if last_error is not None:
            raise last_error

        # Never construct SDK error objects ourselves: their constructors
        # differ between openai majors (3.x requires a real httpx2
        # Response). A plain RuntimeError is caught by both callers.
        raise RuntimeError(
            "All configured AI providers are quota-exhausted"
        )

    async def _find_closure_log_message_with_retry(
        self, channel, thread
    ) -> object | None:
        attempts = max(1, self.closure_search_attempts)
        delay = max(0, self.closure_search_delay)

        for attempt in range(attempts):
            found = await self._find_closure_log_message(channel, thread)

            if found is not None:
                return found

            if attempt + 1 < attempts and delay:
                logger.info(
                    "Closure log not found yet for thread %s; retrying in %ss",
                    thread.id,
                    delay,
                )
                await asyncio.sleep(delay)

        return None

    async def _find_closure_log_message(
        self,
        channel: discord.TextChannel,
        thread,
    ) -> object | None:
        """Find the existing Modmail closure log.

        Returns the message, or None when it has not appeared yet.
        """

        recipient = getattr(thread, "recipient", None)

        if recipient is None:
            logger.warning(
                "Cannot identify closure log: recipient missing for thread %s",
                thread.id,
            )
            return None

        recipient_id = str(recipient.id)

        async for msg in channel.history(limit=100):
            if msg.author != self.bot.user:
                continue

            parts = [msg.content or ""]

            for embed in msg.embeds:
                parts.extend([
                    embed.title or "",
                    embed.description or "",
                    embed.footer.text if embed.footer else "",
                    embed.author.name if embed.author else "",
                ])

                for field in embed.fields:
                    parts.extend([
                        field.name,
                        field.value,
                    ])

            searchable = "\n".join(parts)

            logger.debug(
                "Closure log search | message=%s | recipient=%s | "
                "contains_recipient=%s | contains_closed=%s",
                msg.id,
                recipient_id,
                recipient_id in searchable,
                "Thread Closed" in searchable,
            )

            if (
                recipient_id in searchable
                and "Thread Closed" in searchable
            ):
                logger.info(
                    "Matched closure log: thread=%s message=%s recipient=%s",
                    thread.id,
                    msg.id,
                    recipient_id,
                )
                return msg

        logger.warning(
            "No closure log found for thread=%s recipient=%s",
            thread.id,
            recipient_id,
        )

        return None

    def _get_summary_channel(self):
        if self.summary_channel_id and self.summary_channel_id.isdigit():
            ch = self.bot.get_channel(int(self.summary_channel_id))

            if isinstance(ch, discord.TextChannel):
                return ch

        return None

    async def _post_standalone_summary(
        self,
        target_channel,
        thread,
        closer,
        summary_text,
        entries,
        model_label=None,
    ):
        recipient_label = (
            str(thread.recipient)
            if thread.recipient
            else f"User {thread.id}"
        )
        embed = discord.Embed(
            title=f"AI Ticket Summary • {recipient_label}",
            description=summary_text[:4000],
            color=self.bot.main_color,
        )
        # Name the model that actually produced this summary; the
        # primary model is only the fallback when it is unknown.
        if model_label is None:
            model_label = self.model

        embed.set_footer(
            text=f"User ID: {thread.id} • Closed by {closer} • "
            f"{len(entries)} messages • {model_label}"
        )

        try:
            await target_channel.send(
                embed=embed, allowed_mentions=discord.AllowedMentions.none()
            )
        except Exception:
            logger.exception(
                "Failed to post standalone AI summary for thread %s",
                thread.id,
            )

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        """Cache active Modmail thread messages before channel deletion."""

        if not isinstance(message.channel, discord.TextChannel):
            return

        thread = await self.bot.threads.find(channel=message.channel)

        if not thread:
            return

        channel_id = message.channel.id

        if channel_id not in self.transcript_cache:
            self.transcript_cache[channel_id] = await self._collect_from_history(
                message.channel,
                thread,
            )

        else:
            formatted = self._format_message(message, thread)

            if formatted:
                self.transcript_cache[channel_id].append(formatted)

    @commands.Cog.listener()
    async def on_thread_close(
        self,
        thread,
        closer,
        silent,
        delete_channel,
        message,
        scheduled=None,
    ):
        """Generate an AI summary and append it to the existing closure log."""

        channel_id_guard = None

        try:
            channel_id_guard = thread.channel.id
        except Exception:
            channel_id_guard = None

        if channel_id_guard is not None and channel_id_guard in self._inflight_threads:
            logger.info(
                "Ignoring duplicate close for thread %s", channel_id_guard
            )
            return

        if channel_id_guard is not None:
            self._inflight_threads.add(channel_id_guard)

        try:
            await self._on_thread_close_impl(
                thread, closer, silent, delete_channel, message, scheduled
            )
        finally:
            if channel_id_guard is not None:
                self._inflight_threads.discard(channel_id_guard)

    # -- the close path ---------------------------------------------------

    def _close_target_channel(self):
        """Where a standalone summary would go, or the log channel.

        The dedicated channel wins whenever merge mode is off, even
        when the main log channel is not set — it exists for exactly
        that setup.
        """
        # SUMMARY_CHANNEL_ID only has a destination to send to in
        # standalone mode; merge mode always edits the log channel.
        if not self.merge_into_closure:
            dedicated = self._get_summary_channel()

            if dedicated is not None:
                return dedicated

        return self.bot.log_channel

    async def _collect_close_entries(self, thread, channel_id):
        """Database log first, then the cache, then channel history."""
        entries = await self._collect_from_db(channel_id)
        cached = self.transcript_cache.pop(channel_id, None)

        if not entries and cached:
            entries = cached

        if not entries:
            try:
                entries = await self._collect_from_history(
                    thread.channel,
                    thread,
                )
            except Exception:
                logger.exception(
                    "Failed to collect channel history for thread %s",
                    thread.id,
                )
                return None

        return entries

    async def _summarise_on_close(self, thread, channel_id, entries):
        """Generate the summary, retrying once from the saved log if asked.

        Returns (summary_text, entries, model_label), or
        (None, entries, None). The entries may be replaced by the
        retry's fresh database read.
        """
        try:
            summary_text, model_label = (
                await self._generate_summary_with_model(
                    entries,
                    thread=thread,
                )
            )
        except RateLimitError:
            logger.exception(
                "AI API rate limit reached for thread %s; "
                "every configured provider is exhausted",
                channel_id,
            )
            return None, entries, None

        except APIStatusError as e:
            logger.exception(
                "AI API error for thread %s: status=%s message=%s",
                channel_id,
                e.status_code,
                e.message,
            )
            return None, entries, None

        except Exception:
            if not self.db_retry:
                logger.exception(
                    "Auto-summary failed for thread %s",
                    channel_id,
                )
                return None, entries, None

            logger.exception(
                "Auto-summary failed for thread %s; "
                "retrying once from the saved log",
                channel_id,
            )
            retry_entries = await self._collect_from_db(channel_id)

            if not retry_entries or retry_entries == entries:
                return None, entries, None

            try:
                summary_text, model_label = (
                    await self._generate_summary_with_model(
                        retry_entries,
                        thread=thread,
                    )
                )
            except Exception:
                logger.exception(
                    "Auto-summary retry failed for thread %s; giving up",
                    channel_id,
                )
                return None, entries, None

            return summary_text, retry_entries, model_label

        return summary_text, entries, model_label

    async def _post_fallback_if_enabled(
        self, target_channel, thread, closer, summary_text, entries, model_label=None
    ):
        """Post the summary on its own when the merge cannot happen."""
        if not self.fallback_to_standalone:
            return

        await self._post_standalone_summary(
            target_channel,
            thread,
            closer,
            summary_text,
            entries,
            model_label=model_label,
        )

    def _merged_embed(self, original_embed, recipient_label, summary_text):
        """Clone the closure embed with the summary appended to it."""
        embed = discord.Embed.from_dict(original_embed.to_dict())
        original_description = original_embed.description or ""

        # Strip a previous summary section so a retry never duplicates it.
        if "**AI Ticket Summary" in original_description:
            original_description = original_description.split(
                "**AI Ticket Summary", 1
            )[0].rstrip()

        # Keep the closure header intact: trim the summary, not the
        # whole description, when Discord's 4096 limit would bite.
        header = f"**AI Ticket Summary • {recipient_label}**"
        overhead = len(original_description) + len(header) + 4
        budget = 4096 - overhead

        if budget < 0:
            budget = 0

        embed.description = (
            f"{original_description}\n\n{header}\n\n{summary_text[:budget]}"
        )
        return embed

    async def _merge_into_closure(
        self, target_channel, thread, closer, summary_text, entries, model_label=None
    ):
        """Add the summary to Modmail's closure log, or fall back."""
        # Find the closure log already sent by Modmail.
        try:
            log_message = await self._find_closure_log_message_with_retry(
                target_channel,
                thread,
            )
        except Exception:
            logger.exception(
                "Failed to search for closure log for thread %s",
                thread.id,
            )
            await self._post_fallback_if_enabled(
                target_channel,
                thread,
                closer,
                summary_text,
                entries,
                model_label=model_label,
            )
            return

        if not log_message:
            logger.warning(
                "Could not find closure log message for thread %s",
                thread.id,
            )
            logger.warning(
                "Posting standalone AI summary for thread %s instead",
                thread.id,
            )
            await self._post_fallback_if_enabled(
                target_channel,
                thread,
                closer,
                summary_text,
                entries,
                model_label=model_label,
            )
            return

        if not log_message.embeds:
            logger.warning(
                "Closure log message %s has no embeds",
                log_message.id,
            )
            await self._post_fallback_if_enabled(
                target_channel,
                thread,
                closer,
                summary_text,
                entries,
                model_label=model_label,
            )
            return

        original_embed = log_message.embeds[0]

        if thread.recipient:
            recipient_label = str(thread.recipient)
        else:
            recipient_label = f"User {thread.id}"

        embed = self._merged_embed(
            original_embed, recipient_label, summary_text
        )

        try:
            # Edit the original closure log. Do not send another message.
            await log_message.edit(embed=embed)
            logger.info(
                "Successfully merged AI summary into closure log. "
                "Thread=%s Message=%s",
                thread.id,
                log_message.id,
            )
        except discord.Forbidden:
            logger.exception(
                "Missing permission to edit closure log for thread %s",
                thread.id,
            )
            await self._post_fallback_if_enabled(
                target_channel,
                thread,
                closer,
                summary_text,
                entries,
                model_label=model_label,
            )
        except discord.NotFound:
            logger.warning(
                "Closure log message disappeared before it could be edited "
                "for thread %s",
                thread.id,
            )
            await self._post_fallback_if_enabled(
                target_channel,
                thread,
                closer,
                summary_text,
                entries,
                model_label=model_label,
            )
        except Exception:
            logger.exception(
                "Failed to merge AI summary into closure log for thread %s",
                thread.id,
            )
            await self._post_fallback_if_enabled(
                target_channel,
                thread,
                closer,
                summary_text,
                entries,
                model_label=model_label,
            )

    async def _on_thread_close_impl(
        self,
        thread,
        closer,
        silent,
        delete_channel,
        message,
        scheduled=None,
    ):
        if not self.configured:
            logger.warning("AI summary skipped: no AI provider is configured.")
            return

        target_channel = self._close_target_channel()

        if not target_channel:
            logger.warning(
                "Cannot merge AI summary for thread %s: log channel not found.",
                thread.id,
            )
            return

        channel_id = thread.channel.id
        entries = await self._collect_close_entries(thread, channel_id)

        if entries is None:
            return

        if not entries or len(entries) < self.min_messages:
            logger.info(
                "Skipping auto-summary for thread %s (%s messages, minimum %s)",
                channel_id,
                len(entries),
                self.min_messages,
            )
            return

        summary_text, entries, model_label = await self._summarise_on_close(
            thread, channel_id, entries
        )

        if summary_text is None:
            return

        if not summary_text:
            logger.warning(
                "AI returned an empty summary for thread %s",
                channel_id,
            )
            return

        if not self.merge_into_closure:
            await self._post_standalone_summary(
                target_channel,
                thread,
                closer,
                summary_text,
                entries,
                model_label=model_label,
            )
            return

        await self._merge_into_closure(
            target_channel,
            thread,
            closer,
            summary_text,
            entries,
            model_label=model_label,
        )

    @commands.command(aliases=["sum", "tldr"])
    @checks.has_permissions(PermissionLevel.SUPPORTER)
    async def summary(self, ctx, *, focus: str = None):
        """Manually summarize the current open Modmail thread."""
        # Every reply here carries allowed_mentions=none; nothing a
        # transcript contains can ping anyone through this command.

        if not self.configured:
            return await ctx.send(
                "No AI provider is configured. "
                "Add `AI_API_KEY` or `AI_API_KEYS` in `.env`, "
                "restart the bot, and try again.",
                allowed_mentions=discord.AllowedMentions.none(),
            )

        thread = await self.bot.threads.find(channel=ctx.channel)

        if not thread:
            return await ctx.send(
                "This command can only be used inside an active Modmail thread.",
                allowed_mentions=discord.AllowedMentions.none(),
            )

        now = _monotonic()
        last = self._manual_last.get(ctx.channel.id, 0.0)

        if self.manual_cooldown_seconds and now - last < self.manual_cooldown_seconds:
            wait = int(self.manual_cooldown_seconds - (now - last)) + 1
            return await ctx.send(
                f"Please wait {wait}s before running `?summary` again in this thread.",
                allowed_mentions=discord.AllowedMentions.none(),
            )

        self._manual_last[ctx.channel.id] = now

        async with ctx.typing():
            entries = (
                await self._collect_from_db(ctx.channel.id)
                or self.transcript_cache.get(ctx.channel.id)
                or await self._collect_from_history(ctx.channel, thread)
            )

            if not entries:
                return await ctx.send(
                    "No relayed messages found in this thread to summarize.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )

            try:
                summary_text = await self._generate_summary(
                    entries,
                    focus=focus,
                    thread=thread,
                )

            except RateLimitError:
                return await ctx.send(
                    "API rate limit reached on every configured provider. "
                    "Wait a few seconds, or check the monthly quota, and try again.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )

            except APIStatusError as e:
                # Status only; the provider's message stays in the log.
                logger.warning(
                    "Manual summary API error: status=%s message=%s",
                    e.status_code,
                    e.message,
                )
                return await ctx.send(
                    f"API error (`{e.status_code}`). "
                    "The details are in the bot log.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )

            except Exception:
                logger.exception("Manual summary failed")
                return await ctx.send(
                    "Failed to generate summary. "
                    "The details are in the bot log.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )

            if not summary_text:
                return await ctx.send(
                    "The model returned an empty response.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )

            embed = discord.Embed(
                title="AI Thread Summary",
                description=summary_text[:4000],
                color=self.bot.main_color,
            )

            embed.set_footer(
                text=f"{len(entries)} messages analyzed"
            )

            await ctx.send(
                embed=embed, allowed_mentions=discord.AllowedMentions.none()
            )

    @commands.command()
    @checks.has_permissions(PermissionLevel.ADMINISTRATOR)
    async def summarymodel(self, ctx, model_name: str = None):
        """View or switch the active model ID on the fly."""

        if not model_name:
            fallback = "not configured"

            if self.fallback_provider is not None:
                fallback = (
                    f"`{self.fallback_provider.model}` "
                    f"(`{self.fallback_provider.base_url}`)"
                )

            return await ctx.send(
                f"Current summary model: `{self.model}` (`{self.base_url}`)\n"
                f"Fallback model: {fallback}"
            )

        self.model = model_name.strip()

        if self.primary_provider is not None:
            self.primary_provider.model = self.model

        await ctx.send(
            f"Summary model set to `{self.model}` for this session. "
            f"Update `AI_MODEL={self.model}` in `.env` to keep it across restarts.",
            allowed_mentions=discord.AllowedMentions.none(),
        )

    @commands.command()
    @checks.has_permissions(PermissionLevel.SUPPORTER)
    async def summarystatus(self, ctx):
        """Show provider health without revealing any key."""
        lines = []

        for provider in self.providers:
            parts = [
                f"{provider.label}: `{provider.model}` "
                f"(`{provider.base_url}`), {provider.key_count} key(s)"
            ]

            for state in provider.states:
                tags = []

                if state.quota_until > _now_ts():
                    tags.append("monthly-quota")

                if state.cooldown_until > _monotonic():
                    tags.append(f"cooldown {int(state.cooldown_until - _monotonic())}s")

                if state.last_error:
                    tags.append("last-error")

                suffix = f" [{', '.join(tags)}]" if tags else ""

                parts.append(f"  - key {_key_fp(state.key)}: {state.calls} call(s){suffix}")

            lines.append("\n".join(parts))

        if not self.providers:
            lines.append("No AI provider is configured.")

        if self.last_success:
            ls = self.last_success
            lines.append(
                f"Last success: {ls['provider']} `{ls['model']}` key {ls['key']}, "
                f"{ls['messages']} messages, {ls['chars']} chars, "
                f"{ls['tokens']} tokens, {ls['seconds']}s"
            )

        lines.append(
            f"Style: {self.style}; merge into closure: {self.merge_into_closure}; "
            f"manual cooldown: {self.manual_cooldown_seconds}s"
        )

        embed = discord.Embed(
            title="AI Summary Status",
            description="\n".join(lines)[:4000],
            color=self.bot.main_color,
        )

        await ctx.send(
            embed=embed, allowed_mentions=discord.AllowedMentions.none()
        )


async def setup(bot):
    await bot.add_cog(AISummary(bot))
