import logging
import os

import discord
from discord.ext import commands
from openai import AsyncOpenAI, APIStatusError, RateLimitError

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


class AISummary(commands.Cog):
    def __init__(self, bot):
        self.bot = bot
        self.api_key = os.getenv("AI_API_KEY") or os.getenv("TOKENROUTER_API_KEY")
        self.base_url = os.getenv("AI_BASE_URL", DEFAULT_BASE_URL)
        self.model = os.getenv("AI_MODEL", DEFAULT_MODEL)
        self.summary_channel_id = os.getenv("SUMMARY_CHANNEL_ID")
        # Internal staff notes stay out of external summaries unless the
        # server owner explicitly opts in.
        self.include_internal_notes = _env_bool("AI_INCLUDE_INTERNAL_NOTES")
        # Automatic summaries skip trivial tickets below this many
        # collected messages; manual ?summary ignores the threshold.
        self.min_messages = _env_int("AI_MIN_MESSAGES", 3)
        # "paragraph" (default) writes one short paragraph;
        # "bullets" keeps the longer structured format.
        style = os.getenv("AI_SUMMARY_STYLE", "paragraph").strip().lower()
        self.style = style if style in ("paragraph", "bullets") else "paragraph"
        self.client = (
            AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            if self.api_key
            else None
        )
        self.transcript_cache: dict[int, list[str]] = {}

    def cog_unload(self):
        if self.client:
            self.bot.loop.create_task(self.client.close())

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

        # Internal notes and internal messages are bot embeds in the
        # thread channel; keep them out unless explicitly included.
        if "internal" in footer.lower() and not self.include_internal_notes:
            return None

        if footer.startswith("User ID:"):
            role = "User"
        elif footer:
            role = f"Staff ({footer})"
        else:
            role = "Message"

        return f"[{role}] {sender}: {content}"

    def _format_plain_message(self, msg: discord.Message, thread=None) -> str | None:
        # Staff replies in the thread channel are plain messages, not
        # embeds. Relayed user messages arrive as embeds and are handled
        # above, so anything plain here from a non-bot author is staff
        # (or the ticket recipient writing in-channel, if enabled).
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
        return self._format_embed_message(msg) or self._format_plain_message(msg, thread)

    async def _collect_from_history(
        self, channel: discord.TextChannel, thread=None, limit: int = 150
    ) -> list[str]:
        entries = []
        async for msg in channel.history(limit=limit, oldest_first=True):
            formatted = self._format_message(msg, thread)
            if formatted:
                entries.append(formatted)
        return entries

    async def _collect_from_db(self, channel_id: int) -> list[str]:
        """Fallback to Modmail's MongoDB log if the bot restarted and cache is empty."""
        try:
            log_data = await self.bot.api.get_log(channel_id)
        except Exception:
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
            author = m.get("author", {}).get("name", "Unknown")
            role = "Staff" if m.get("author", {}).get("mod") else "User"
            if msg_type == "internal":
                role = "Internal Note"
            elif msg_type == "anonymous":
                # Anonymous replies are relayed without the staff name;
                # keep it that way in the transcript given to the model.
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
        self, entries: list[str], focus: str = None, thread=None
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
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT_PARAGRAPH if paragraph else SYSTEM_PROMPT_BULLETS,
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=300 if paragraph else 800,
        )
        return (response.choices[0].message.content or "").strip()

    def _get_target_log_channel(self) -> discord.TextChannel | None:
        if self.summary_channel_id and self.summary_channel_id.isdigit():
            ch = self.bot.get_channel(int(self.summary_channel_id))
            if isinstance(ch, discord.TextChannel):
                return ch
        return self.bot.log_channel

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        """Cache active Modmail thread messages before the channel is deleted on close."""
        if not isinstance(message.channel, discord.TextChannel):
            return

        thread = await self.bot.threads.find(channel=message.channel)
        if not thread:
            return

        channel_id = message.channel.id
        if channel_id not in self.transcript_cache:
            self.transcript_cache[channel_id] = await self._collect_from_history(
                message.channel, thread
            )
        else:
            formatted = self._format_message(message, thread)
            if formatted:
                self.transcript_cache[channel_id].append(formatted)

    @commands.Cog.listener()
    async def on_thread_close(
        self, thread, closer, silent, delete_channel, message, scheduled=None
    ):
        """Automatically post an AI summary when a ticket closes."""
        if not self.client:
            return

        target_channel = self._get_target_log_channel()
        if not target_channel:
            return

        channel_id = thread.channel.id
        # Prefer the saved log: it distinguishes relayed messages from
        # internal staff-only ones, which channel history cannot.
        cached = self.transcript_cache.pop(channel_id, None)
        entries = (
            await self._collect_from_db(channel_id)
            or cached
            or await self._collect_from_history(thread.channel, thread)
        )
        if not entries or len(entries) < self.min_messages:
            logger.info(
                "Skipping auto-summary for thread %s (%s messages, minimum %s)",
                channel_id,
                len(entries),
                self.min_messages,
            )
            return

        try:
            summary_text = await self._generate_summary(entries, thread=thread)
        except Exception:
            logger.exception(
                "Auto-summary failed for thread %s; retrying once from the saved log",
                channel_id,
            )
            retry_entries = await self._collect_from_db(channel_id)
            if not retry_entries or retry_entries == entries:
                return
            entries = retry_entries
            try:
                summary_text = await self._generate_summary(entries, thread=thread)
            except Exception:
                logger.exception(
                    "Auto-summary retry failed for thread %s; giving up", channel_id
                )
                return

        if not summary_text:
            return

        recipient_label = str(thread.recipient) if thread.recipient else f"User {thread.id}"
        embed = discord.Embed(
            title=f"AI Ticket Summary • {recipient_label}",
            description=summary_text[:4000],
            color=self.bot.main_color,
        )
        embed.set_footer(
            text=f"User ID: {thread.id} • Closed by {closer} • {len(entries)} messages • {self.model}"
        )
        await target_channel.send(embed=embed)

    @commands.command(aliases=["sum", "tldr"])
    @checks.has_permissions(PermissionLevel.SUPPORTER)
    async def summary(self, ctx, *, focus: str = None):
        """Manually summarize the current open Modmail thread."""
        if not self.client:
            return await ctx.send("Missing `AI_API_KEY` in `.env`. Add your key and restart the bot.")

        thread = await self.bot.threads.find(channel=ctx.channel)
        if not thread:
            return await ctx.send("This command can only be used inside an active Modmail thread.")

        async with ctx.typing():
            entries = (
                await self._collect_from_db(ctx.channel.id)
                or self.transcript_cache.get(ctx.channel.id)
                or await self._collect_from_history(ctx.channel, thread)
            )
            if not entries:
                return await ctx.send("No relayed messages found in this thread to summarize.")

            try:
                summary_text = await self._generate_summary(entries, focus=focus, thread=thread)
            except RateLimitError:
                return await ctx.send("API rate limit reached. Wait a few seconds and try again.")
            except APIStatusError as e:
                return await ctx.send(f"API error (`{e.status_code}`): {e.message}")
            except Exception as e:
                return await ctx.send(f"Failed to generate summary: `{e}`")

            if not summary_text:
                return await ctx.send("The model returned an empty response.")

            embed = discord.Embed(
                title="AI Thread Summary",
                description=summary_text[:4000],
                color=self.bot.main_color,
            )
            embed.set_footer(text=f"Model: {self.model} • {len(entries)} messages analyzed")
            await ctx.send(embed=embed)

    @commands.command()
    @checks.has_permissions(PermissionLevel.ADMINISTRATOR)
    async def summarymodel(self, ctx, model_name: str = None):
        """View or switch the active model ID on the fly."""
        if not model_name:
            return await ctx.send(f"Current summary model: `{self.model}` (`{self.base_url}`)")

        self.model = model_name.strip()
        await ctx.send(
            f"Summary model set to `{self.model}` for this session. "
            f"Update `AI_MODEL={self.model}` in `.env` to keep it across restarts."
        )


async def setup(bot):
    await bot.add_cog(AISummary(bot))
