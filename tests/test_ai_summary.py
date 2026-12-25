# Copyright (c) 2026 Nadeshiko
# Licensed under the EUPL.
# SPDX-License-Identifier: EUPL-1.2

"""Stubbed-provider regression tests for ai_summary.py.

Run with either of:
    python tests/test_ai_summary.py
    python -m pytest tests/test_ai_summary.py

No API keys, Discord, or network access are needed: the Discord and
OpenAI clients are replaced with in-process fakes before the plugin
module is imported.
"""

import asyncio
import os
import sys
import tempfile
import types


def _make_module(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class _AllowedMentions:
    @staticmethod
    def none():
        return "none"


class _FakeEmbed:
    def __init__(self, title=None, description="", color=None):
        self.title = title
        self.description = description
        self.color = color
        self.footer_text = None

    def set_footer(self, text=None):
        self.footer_text = text

    def to_dict(self):
        return {"description": self.description}

    @staticmethod
    def from_dict(data):
        return _FakeEmbed(description=data.get("description", ""))


class _FakeAPIStatusError(Exception):
    def __init__(self, message, status_code=500, body=None, response=None, **kwargs):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.body = body
        self.response = response


class _FakeRateLimitError(_FakeAPIStatusError):
    pass


class _FakeAsyncOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


_fake_discord = _make_module("discord")
_fake_discord.TextChannel = type("TextChannel", (), {})
_fake_discord.Message = type("Message", (), {})
_fake_discord.Embed = _FakeEmbed
_fake_discord.AllowedMentions = _AllowedMentions
_fake_discord.Forbidden = type("Forbidden", (Exception,), {})
_fake_discord.NotFound = type("NotFound", (Exception,), {})

class _FakeCog:
    @staticmethod
    def listener(*args, **kwargs):
        return lambda f: f


_fake_commands = _make_module("discord.ext.commands")
_fake_commands.Cog = _FakeCog
_fake_commands.listener = lambda *a, **k: (lambda f: f)
_fake_commands.command = lambda *a, **k: (lambda f: f)

_fake_openai = _make_module("openai")
_fake_openai.AsyncOpenAI = _FakeAsyncOpenAI
_fake_openai.APIStatusError = _FakeAPIStatusError
_fake_openai.RateLimitError = _FakeRateLimitError


class _FakeChecks:
    @staticmethod
    def has_permissions(*args, **kwargs):
        return lambda f: f


class _FakePermissionLevel:
    SUPPORTER = 1
    ADMINISTRATOR = 2


_make_module("discord.ext")
sys.modules["discord.ext"].commands = _fake_commands
_make_module("core")
_make_module("core.checks", has_permissions=_FakeChecks.has_permissions)
sys.modules["core"].checks = sys.modules["core.checks"]
_make_module("core.models", PermissionLevel=_FakePermissionLevel)
sys.modules["core"].models = sys.modules["core.models"]


class _FakeResponse:
    def __init__(self, text):
        self.choices = [
            types.SimpleNamespace(
                message=types.SimpleNamespace(content=text)
            )
        ]
        self.usage = types.SimpleNamespace(
            prompt_tokens=10, completion_tokens=5
        )


class _FakeCompletions:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        kind, payload = self.behaviour

        if kind == "ok":
            return _FakeResponse(payload)

        raise payload


def _client_with(behaviour):
    return types.SimpleNamespace(
        chat=types.SimpleNamespace(
            completions=_FakeCompletions(behaviour)
        )
    )


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATE_DIR = tempfile.mkdtemp(prefix="ai-summary-state-")
_STATE_PATH = os.path.join(_STATE_DIR, "state-test.json")


def _make_cog(extra_env):
    for key in list(os.environ):
        if key.startswith(("AI_", "TOKENROUTER", "SUMMARY_")):
            del os.environ[key]

    os.environ["AI_STATE_PATH"] = _STATE_PATH
    os.environ.update(extra_env)

    sys.path.insert(0, _REPO_ROOT)
    sys.modules.pop("ai_summary", None)
    import ai_summary

    cog = ai_summary.AISummary.__new__(ai_summary.AISummary)
    cog.__init__(types.SimpleNamespace())
    return ai_summary, cog


def _reset_state_file():
    if os.path.exists(_STATE_PATH):
        os.remove(_STATE_PATH)


async def _run_all():
    results = []

    def check(name, condition):
        results.append((name, bool(condition)))

    # 1. The documented defaults survive construction.
    _, cog = _make_cog({"AI_API_KEY": "only-key"})
    check(
        "documented defaults survive construction",
        cog.merge_into_closure is True
        and cog.fallback_to_standalone is True
        and cog.db_retry is True
        and cog.min_messages == 0
        and cog.style == "bullets"
        and cog.mask_anonymous_authors is False,
    )

    # 2. Fallback-only configuration is usable (no primary key).
    _, cog2 = _make_cog(
        {
            "AI_FALLBACK_API_KEY": "fallback-only-key",
            "AI_FALLBACK_BASE_URL": "https://example.invalid/v1",
            "AI_FALLBACK_MODEL": "fallback-model",
        }
    )
    check("fallback-only provider is configured", cog2.configured)
    cog2.providers[0].states[0].client = _client_with(("ok", "from fallback"))
    text, model_label = await cog2._generate_summary_with_model(
        ["[User] a: hello"]
    )
    check(
        "fallback-only config generates",
        text == "from fallback" and model_label == "fallback-model",
    )

    # 3. A non-429 4xx on the primary falls over to the fallback provider.
    _, cog3 = _make_cog(
        {
            "AI_API_KEY": "primary-key",
            "AI_FALLBACK_API_KEY": "fallback-key",
            "AI_FALLBACK_MODEL": "fallback-model",
        }
    )
    cog3.providers[0].states[0].client = _client_with(
        ("raise", _FakeAPIStatusError("bad model", 400))
    )
    cog3.providers[1].states[0].client = _client_with(("ok", "after 400"))
    text3 = await cog3._generate_summary(["[User] a: hello"])
    check("primary 4xx falls over to fallback provider", text3 == "after 400")

    # 4. Monthly quota latches the key and persists across a restart.
    _reset_state_file()
    _, cog4 = _make_cog(
        {
            "AI_API_KEYS": "key-one,key-two",
            "AI_FALLBACK_API_KEY": "fallback-key",
            "AI_FALLBACK_MODEL": "fallback-model",
        }
    )
    p0, p1 = cog4.providers[0].states
    p0.client = _client_with(
        ("raise", _FakeRateLimitError("429 monthly_quota_exceeded", 429))
    )
    p1.client = _client_with(
        ("raise", _FakeRateLimitError("429 monthly_quota_exceeded", 429))
    )
    cog4.providers[1].states[0].client = _client_with(("ok", "fallback used"))
    text4 = await cog4._generate_summary(["[User] a: hi"])
    check("monthly quota falls over to fallback", text4 == "fallback used")
    check("both keys latched", p0.quota_until > 0 and p1.quota_until > 0)

    _, cog4b = _make_cog({"AI_API_KEYS": "key-one,key-two"})
    restored = [s.quota_until > 0 for s in cog4b.providers[0].states]
    check("quota latch restored after restart", all(restored))

    # 5. Standalone footer names the model that actually answered.
    _, cog5 = _make_cog(
        {
            "AI_API_KEY": "primary-key",
            "AI_MODEL": "primary-model",
            "AI_FALLBACK_API_KEY": "fallback-key",
            "AI_FALLBACK_MODEL": "fallback-model",
        }
    )
    cog5.providers[0].states[0].client = _client_with(
        ("raise", _FakeAPIStatusError("bad model", 400))
    )
    cog5.providers[1].states[0].client = _client_with(("ok", "via fallback"))
    _text5, label5 = await cog5._generate_summary_with_model(
        ["[User] a: hello"]
    )
    check("winning model label is the fallback", label5 == "fallback-model")

    sent = {}

    class _FakeChannel:
        async def send(self, embed=None, allowed_mentions=None, **kwargs):
            sent["embed"] = embed
            sent["allowed_mentions"] = allowed_mentions

    cog5.bot = types.SimpleNamespace(main_color=0)
    thread = types.SimpleNamespace(
        recipient="someuser", id=12345
    )
    await cog5._post_standalone_summary(
        _FakeChannel(),
        thread,
        "closer",
        "summary body",
        ["[User] a: hello"],
        model_label=label5,
    )
    footer = sent["embed"].footer_text or ""
    check(
        "standalone footer names the winning model",
        "fallback-model" in footer,
    )
    check(
        "standalone send disables mentions",
        sent["allowed_mentions"] == "none",
    )

    # 6. Dedicated channel wins when merge mode is off, with no log channel.
    _, cog6 = _make_cog(
        {
            "AI_API_KEY": "only-key",
            "AI_MERGE_INTO_CLOSURE": "false",
            "SUMMARY_CHANNEL_ID": "999888777",
        }
    )
    dedicated = _fake_discord.TextChannel()
    dedicated.id = 999888777
    cog6.bot = types.SimpleNamespace(
        log_channel=None,
        get_channel=lambda cid: dedicated if cid == 999888777 else None,
    )
    check(
        "dedicated channel resolves without a log channel",
        cog6._close_target_channel() is dedicated,
    )

    return results


def main():
    results = asyncio.run(_run_all())

    for name, ok in results:
        print(("PASS " if ok else "FAIL ") + name)

    if not all(ok for _, ok in results):
        sys.exit(1)

    print("ALL_OK")


if __name__ == "__main__":
    main()
