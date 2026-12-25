import asyncio
import logging
import os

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


class _Provider:
    """One OpenAI-compatible endpoint with its own key list and model."""

    __slots__ = ("label", "base_url", "model", "key_count", "client")

    def __init__(self, label, keys, base_url, model):
        self.label = label
        self.base_url = base_url
        self.model = model
        self.key_count = len(keys)
        self.client = AsyncOpenAI(api_key=keys[0], base_url=base_url) if keys else None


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

        if primary.client is not None:
            self.providers.append(primary)

        if fallback_keys:
            fallback = _Provider(
                "fallback", fallback_keys, fallback_base_url, fallback_model
            )
            self.fallback_provider = fallback

            if fallback.client is not None:
                self.providers.append(fallback)
        else:
            self.fallback_provider = None

        # Legacy single-key attribute: availability checks use `self.client`.
        self.client = primary.client

        # Provider labels that last hit a monthly-quota 429 in this process.
        # They stay out of rotation until the bot restarts, so an exhausted
        # free key is not retried on every ticket close.
        self._quota_exhausted = set()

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

    def cog_unload(self):
        for provider in self.providers:
            if provider.client:
                self.bot.loop.create_task(provider.client.close())

    def _format_embed_message(self, msg: discord.Message) -> str | None:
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

        sender = emb.author.name if emb.author and emb.author.name else "Unknown"
        footer = emb.footer.text if emb.footer and emb.footer.text else ""

        if "internal" in footer.lower() and not self.include_internal_notes:
            return None

        if footer.startswith("User ID:"):
            role = "User"
        elif "Anonymous Reply" in footer:
            role = "Staff"
        else:
            role = f"Staff ({footer})" if footer else "Message"

        return f"[{role}] {sender}: {content}"

    def _format_plain_message(
        self, msg: discord.Message, thread=None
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

    def _format_message(self, msg: discord.Message, thread=None) -> str | None:
        return self._format_embed_message(msg) or self._format_plain_message(
            msg, thread
        )

    async def _collect_from_history(
        self,
        channel: discord.TextChannel,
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
        """Fallback to Modmail's MongoDB log."""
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

    async def _generate_summary(
        self,
        entries: list[str],
        focus: str = None,
        thread=None,
    ) -> str:
        transcript = "\n".join(entries)[-30000:]
        prompt = f"Thread transcript:\n\n{transcript}"

        opener = getattr(thread, "recipient", None)
        staff = self._staff_names(entries)

        if opener is not None or staff:
            header = []

            if opener is not None:
                header.append(f"Ticket opener ([User]): {opener}")

            if staff:
                header.append("Staff involved ([Staff]): " + ", ".join(staff))

            prompt = "\n".join(header) + "\n\n" + prompt

        if focus:
            prompt += f"\n\nSpecific question/focus from staff: {focus}"

        paragraph = self.style == "paragraph"
        system_content = (
            SYSTEM_PROMPT_PARAGRAPH if paragraph else SYSTEM_PROMPT_BULLETS
        )
        max_tokens = 300 if paragraph else 800

        last_error = None

        for provider in self.providers:
            if provider.label in self._quota_exhausted:
                continue

            try:
                response = await provider.client.chat.completions.create(
                    model=provider.model,
                    messages=[
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3,
                    max_tokens=max_tokens,
                )
            except RateLimitError as exc:
                last_error = exc
                logger.warning(
                    "AI provider %s rate limited (model=%s): %s",
                    provider.label,
                    provider.model,
                    _error_text(exc),
                )

                if _is_monthly_quota_error(exc):
                    self._quota_exhausted.add(provider.label)
                    logger.warning(
                        "AI provider %s monthly quota exhausted; "
                        "skipping it until the bot restarts",
                        provider.label,
                    )
                continue
            except APIStatusError as exc:
                last_error = exc

                if exc.status_code >= 500:
                    logger.warning(
                        "AI provider %s failed with status %s; "
                        "trying the next provider",
                        provider.label,
                        exc.status_code,
                    )
                    continue

                raise

            return (response.choices[0].message.content or "").strip()

        if last_error is not None:
            raise last_error

        raise RateLimitError(
            "All configured AI providers are quota-exhausted",
            response=None,
            body=None,
        )

    async def _find_closure_log_message(
        self,
        channel: discord.TextChannel,
        thread,
    ) -> discord.Message | None:
        """Find the existing Modmail closure log."""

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

    def _get_summary_channel(self) -> discord.TextChannel | None:
        if self.summary_channel_id and self.summary_channel_id.isdigit():
            ch = self.bot.get_channel(int(self.summary_channel_id))

            if isinstance(ch, discord.TextChannel):
                return ch

        return None

    def _get_target_log_channel(self) -> discord.TextChannel | None:
        dedicated = self._get_summary_channel()

        if dedicated is not None:
            return dedicated

        return self.bot.log_channel

    async def _post_standalone_summary(
        self,
        target_channel,
        thread,
        closer,
        summary_text,
        entries,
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
        embed.set_footer(
            text=f"User ID: {thread.id} • Closed by {closer} • "
            f"{len(entries)} messages • {self.model}"
        )

        try:
            await target_channel.send(embed=embed)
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

        if not self.client:
            logger.warning(
                "AI summary skipped: API client is not configured."
            )
            return

        target_channel = self.bot.log_channel

        if not target_channel:
            logger.warning(
                "Cannot merge AI summary for thread %s: log channel not found.",
                thread.id,
            )
            return

        channel_id = thread.channel.id
        cached = self.transcript_cache.pop(channel_id, None)
        # SUMMARY_CHANNEL_ID only has a destination to send to in
        # standalone mode; merge mode always edits the log channel.
        if not self.merge_into_closure:
            dedicated = self._get_summary_channel()

            if dedicated is not None:
                target_channel = dedicated

        # Prefer the saved database log, then cache, then channel history.
        entries = await self._collect_from_db(channel_id)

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
                return

        if not entries or len(entries) < self.min_messages:
            logger.info(
                "Skipping auto-summary for thread %s (%s messages, minimum %s)",
                channel_id,
                len(entries),
                self.min_messages,
            )
            return

        try:
            summary_text = await self._generate_summary(
                entries,
                thread=thread,
            )

        except RateLimitError:
            logger.exception(
                "AI API rate limit reached for thread %s; "
                "every configured provider is exhausted",
                channel_id,
            )
            return

        except APIStatusError as e:
            logger.exception(
                "AI API error for thread %s: status=%s message=%s",
                channel_id,
                e.status_code,
                e.message,
            )
            return

        except Exception:
            if not self.db_retry:
                logger.exception(
                    "Auto-summary failed for thread %s",
                    channel_id,
                )
                return

            logger.exception(
                "Auto-summary failed for thread %s; "
                "retrying once from the saved log",
                channel_id,
            )
            retry_entries = await self._collect_from_db(channel_id)

            if not retry_entries or retry_entries == entries:
                return

            entries = retry_entries

            try:
                summary_text = await self._generate_summary(
                    entries,
                    thread=thread,
                )
            except Exception:
                logger.exception(
                    "Auto-summary retry failed for thread %s; giving up",
                    channel_id,
                )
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
            )

            return

        # Find the closure log already sent by Modmail.
        try:
            log_message = await self._find_closure_log_message(
                target_channel,
                thread,
            )

        except Exception:
            logger.exception(
                "Failed to search for closure log for thread %s",
                thread.id,
            )

            if self.fallback_to_standalone:
                await self._post_standalone_summary(
                    target_channel,
                    thread,
                    closer,
                    summary_text,
                    entries,
                )
            return

        if not log_message:
            logger.warning(
                "Could not find closure log message for thread %s",
                thread.id,
            )

            if self.fallback_to_standalone:
                logger.warning(
                    "Posting standalone AI summary for thread %s instead",
                    thread.id,
                )
                await self._post_standalone_summary(
                    target_channel,
                    thread,
                    closer,
                    summary_text,
                    entries,
                )
            return

        if not log_message.embeds:
            logger.warning(
                "Closure log message %s has no embeds",
                log_message.id,
            )

            if self.fallback_to_standalone:
                await self._post_standalone_summary(
                    target_channel,
                    thread,
                    closer,
                    summary_text,
                    entries,
                )
            return

        original_embed = log_message.embeds[0]

        recipient_label = (
            str(thread.recipient)
            if thread.recipient
            else f"User {thread.id}"
        )

        # Clone the original embed to preserve its existing information.
        embed = discord.Embed.from_dict(original_embed.to_dict())

        summary_section = (
            f"**AI Ticket Summary • {recipient_label}**\n\n"
            f"{summary_text}"
        )

        original_description = original_embed.description or ""

        if "**AI Ticket Summary" not in original_description:
            combined_description = (
                f"{original_description}\n\n{summary_section}"
                if original_description
                else summary_section
            )
        else:
            combined_description = (
                original_description.split(
                    "**AI Ticket Summary",
                    1,
                )[0].rstrip()
                + "\n\n"
                + summary_section
            )

        # Keep the closure header intact: trim the summary, not the
        # whole description, when Discord's 4096 limit would bite.
        budget = 4096 - len(original_description) - 6

        if budget < 1:
            budget = 0

        trimmed_summary = summary_text[:budget]
        embed.description = (
            f"{original_description}\n\n"
            f"**AI Ticket Summary • {recipient_label}**\n\n{trimmed_summary}"
        )[:4096]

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

            if self.fallback_to_standalone:
                await self._post_standalone_summary(
                    target_channel,
                    thread,
                    closer,
                    summary_text,
                    entries,
                )

        except discord.NotFound:
            logger.warning(
                "Closure log message disappeared before it could be edited "
                "for thread %s",
                thread.id,
            )

            if self.fallback_to_standalone:
                await self._post_standalone_summary(
                    target_channel,
                    thread,
                    closer,
                    summary_text,
                    entries,
                )

        except Exception:
            logger.exception(
                "Failed to merge AI summary into closure log for thread %s",
                thread.id,
            )

            if self.fallback_to_standalone:
                await self._post_standalone_summary(
                    target_channel,
                    thread,
                    closer,
                    summary_text,
                    entries,
                )

    @commands.command(aliases=["sum", "tldr"])
    @checks.has_permissions(PermissionLevel.SUPPORTER)
    async def summary(self, ctx, *, focus: str = None):
        """Manually summarize the current open Modmail thread."""

        if not self.client:
            return await ctx.send(
                "Missing `AI_API_KEY` or `AI_API_KEYS` in `.env`. "
                "Add your key(s) and restart the bot."
            )

        thread = await self.bot.threads.find(channel=ctx.channel)

        if not thread:
            return await ctx.send(
                "This command can only be used inside an active Modmail thread."
            )

        async with ctx.typing():
            entries = (
                await self._collect_from_db(ctx.channel.id)
                or self.transcript_cache.get(ctx.channel.id)
                or await self._collect_from_history(ctx.channel, thread)
            )

            if not entries:
                return await ctx.send(
                    "No relayed messages found in this thread to summarize."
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
                    "Wait a few seconds, or check the monthly quota, and try again."
                )

            except APIStatusError as e:
                return await ctx.send(
                    f"API error (`{e.status_code}`): {e.message}"
                )

            except Exception as e:
                logger.exception("Manual summary failed")
                return await ctx.send(
                    f"Failed to generate summary: `{e}`"
                )

            if not summary_text:
                return await ctx.send(
                    "The model returned an empty response."
                )

            embed = discord.Embed(
                title="AI Thread Summary",
                description=summary_text[:4000],
                color=self.bot.main_color,
            )

            embed.set_footer(
                text=f"{len(entries)} messages analyzed"
            )

            await ctx.send(embed=embed)

    @commands.command()
    @checks.has_permissions(PermissionLevel.ADMINISTRATOR)
    async def summarymodel(self, ctx, model_name: str = None):
        """View or switch the active model ID on the fly."""

        if not model_name:
            fallback = ".."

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
            f"Update `AI_MODEL={self.model}` in `.env` to keep it across restarts."
        )


async def setup(bot):
    await bot.add_cog(AISummary(bot))
