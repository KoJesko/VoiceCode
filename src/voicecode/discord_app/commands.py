"""Slash commands.

Every command re-checks scope through `interaction_gate` before doing anything. That
is redundant with guild-scoped registration, and deliberately so: registration scope is
a Discord-side convenience that says which commands are *offered*, not which are
*honoured*.

/approve and /deny are the only paths that can answer a permission prompt. Nothing
spoken ever resolves one.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

import discord
from discord import app_commands

from ..bridge.base import BridgeError, PermissionDecision
from ..bridge.conversations import SavedConversation, list_conversations
from ..config import WakeMode, describe_scope
from .scoping import interaction_gate, log_refusal

log = logging.getLogger(__name__)


def register_commands(bot) -> None:  # noqa: C901 - a flat command table reads better
    tree = bot.tree

    async def guard(interaction: discord.Interaction) -> bool:
        """Gate 3. Returns True if the caller may proceed."""
        decision = interaction_gate(
            bot.config.snapshot,
            getattr(interaction.guild, "id", None),
            getattr(interaction.user, "id", None),
        )
        if decision:
            return True
        log_refusal(
            "interaction",
            decision,
            guild=getattr(interaction.guild, "id", None),
            user=getattr(interaction.user, "id", None),
            command=getattr(interaction.command, "name", None),
        )
        await interaction.response.send_message(f"Refused: {decision.reason}", ephemeral=True)
        return False

    # -- connection ------------------------------------------------------------

    @tree.command(name="join", description="Join your voice channel and start listening")
    @app_commands.describe(channel="Voice channel to join (defaults to yours)")
    async def join(
        interaction: discord.Interaction, channel: discord.VoiceChannel | None = None
    ) -> None:
        if not await guard(interaction):
            return
        target = channel or getattr(getattr(interaction.user, "voice", None), "channel", None)
        await interaction.response.defer(ephemeral=True)
        ok, message = await bot.join_if_allowed(
            getattr(interaction.guild, "id", None), target
        )
        await interaction.followup.send(
            message if ok else f"Refused: {message}", ephemeral=True
        )

    @tree.command(name="leave", description="Leave the voice channel")
    async def leave(interaction: discord.Interaction) -> None:
        if not await guard(interaction):
            return
        left = await bot.leave_guild_voice(interaction.guild.id, "requested")
        await interaction.response.send_message(
            "Left the voice channel." if left else "Not connected.", ephemeral=True
        )

    # -- audio -----------------------------------------------------------------

    @tree.command(name="mute", description="Stop or resume transcribing without leaving")
    @app_commands.describe(muted="True to stop listening, False to resume")
    async def mute(interaction: discord.Interaction, muted: bool = True) -> None:
        if not await guard(interaction):
            return
        session = bot.session_for(interaction.guild.id)
        sink = getattr(session, "sink", None) if session else None
        if sink is None:
            await interaction.response.send_message("Not connected.", ephemeral=True)
            return
        sink.set_muted(muted)
        await interaction.response.send_message(
            "Muted — audio is dropped at the sink." if muted else "Listening again.",
            ephemeral=True,
        )

    @tree.command(name="voice", description="Change the Kokoro voice")
    @app_commands.describe(name="Kokoro voice name, e.g. af_heart")
    async def voice(interaction: discord.Interaction, name: str) -> None:
        if not await guard(interaction):
            return
        bot.tts.set_voice(name)
        await interaction.response.send_message(f"Voice set to `{name}`.", ephemeral=True)

    @tree.command(name="models", description="Model residency; optionally unload them now")
    @app_commands.describe(unload="Unload both models now, freeing their VRAM")
    async def models(interaction: discord.Interaction, unload: bool = False) -> None:
        if not await guard(interaction):
            return
        managed = [m for m in (getattr(bot.asr, "model", None), getattr(bot.tts, "model", None))
                   if m is not None]
        if not managed:
            await interaction.response.send_message(
                "This build does not manage model residency.", ephemeral=True
            )
            return

        await interaction.response.defer(ephemeral=True)
        if unload:
            # Off the event loop: freeing CUDA memory is slow, and the loop is also
            # decoding audio. A model in use refuses and says so below.
            for model in managed:
                await asyncio.to_thread(model.unload_now)

        minutes = bot.config.settings.model_idle_unload_minutes
        policy = (
            f"unloading after {minutes} min idle" if minutes > 0 else "always resident"
        )
        lines = [f"**Models** — {policy}"]
        lines += [f"{m.name}: {m.residency()} ({m.loads} load(s), {m.unloads} unload(s))"
                  for m in managed]
        lines.append(_gpu_line())
        await interaction.followup.send("\n".join(lines), ephemeral=True)

    @tree.command(name="mode", description="Set the wake gate")
    @app_commands.describe(gate="always, wakeword, or ptt")
    @app_commands.choices(
        gate=[
            app_commands.Choice(name="always", value="always"),
            app_commands.Choice(name="wakeword", value="wakeword"),
            app_commands.Choice(name="ptt", value="ptt"),
        ]
    )
    async def mode(interaction: discord.Interaction, gate: str) -> None:
        if not await guard(interaction):
            return
        bot.config.settings.wake_mode = WakeMode(gate)
        extra = ""
        if gate == "wakeword":
            extra = f" Wake word: “{bot.config.settings.wake_word}”."
        elif gate == "ptt":
            extra = " Use `/ptt` to open and close the mic."
        await interaction.response.send_message(
            f"Wake mode set to `{gate}`.{extra}", ephemeral=True
        )

    @tree.command(name="ptt", description="Open or close push-to-talk")
    @app_commands.describe(open="True to start accepting speech, False to stop")
    async def ptt(interaction: discord.Interaction, open: bool = True) -> None:
        if not await guard(interaction):
            return
        session = bot.session_for(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("Not connected.", ephemeral=True)
            return
        session.set_ptt(open)
        await interaction.response.send_message(
            "Push-to-talk open." if open else "Push-to-talk closed.", ephemeral=True
        )

    @tree.command(name="stop", description="Stop in-flight playback")
    async def stop(interaction: discord.Interaction) -> None:
        if not await guard(interaction):
            return
        session = bot.session_for(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("Not connected.", ephemeral=True)
            return
        dropped = session.stop_playback()
        await interaction.response.send_message(
            f"Playback stopped ({dropped} frame(s) dropped).", ephemeral=True
        )

    # -- Claude Code -----------------------------------------------------------

    @tree.command(name="interrupt", description="Interrupt the in-flight Claude Code turn")
    async def interrupt(interaction: discord.Interaction) -> None:
        if not await guard(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        await bot.bridge.interrupt()
        session = bot.session_for(interaction.guild.id)
        if session is not None:
            session.stop_playback()
        await interaction.followup.send("Interrupt sent to Claude Code.", ephemeral=True)

    @tree.command(name="cd", description="Change the directory Claude Code works in")
    @app_commands.describe(
        path="Absolute, ~/..., or relative to the current directory. Empty shows it."
    )
    async def cd(interaction: discord.Interaction, path: str | None = None) -> None:
        if not await guard(interaction):
            return
        set_cwd = getattr(bot.bridge, "set_cwd", None)
        if set_cwd is None:
            await interaction.response.send_message(
                f"The {bot.bridge.kind} bridge drives a Claude Code session that is "
                "already running, so change directory in that session itself.",
                ephemeral=True,
            )
            return
        if not path or not path.strip():
            await interaction.response.send_message(
                f"Claude Code works in `{bot.bridge.cwd}`.", ephemeral=True
            )
            return
        try:
            new_cwd = set_cwd(path)
        except BridgeError as exc:
            await interaction.response.send_message(f"Refused: {exc}", ephemeral=True)
            return
        for session in list(bot.sessions.values()):
            session.forget_conversation()
        log.warning(
            "working directory set to %s by %s (%s)",
            new_cwd, interaction.user, getattr(interaction.user, "id", "?"),
        )
        await interaction.response.send_message(
            f"Claude Code now works in `{new_cwd}`. This starts a new conversation.",
            ephemeral=True,
        )

    @cd.autocomplete("path")
    async def cd_autocomplete(
        interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        # Suggestions list directory names, so they get the same gate as the command.
        if not interaction_gate(
            bot.config.snapshot,
            getattr(interaction.guild, "id", None),
            getattr(interaction.user, "id", None),
        ):
            return []
        base = getattr(bot.bridge, "cwd", None)
        if base is None:
            return []
        return [app_commands.Choice(name=p, value=p) for p in complete_dirs(base, current)]

    @tree.command(name="resume", description="Continue a saved Claude Code conversation")
    @app_commands.describe(
        conversation="Pick from the list. Empty resumes the most recent one here."
    )
    async def resume(
        interaction: discord.Interaction, conversation: str | None = None
    ) -> None:
        if not await guard(interaction):
            return
        do_resume = getattr(bot.bridge, "resume", None)
        if do_resume is None:
            await interaction.response.send_message(
                f"The {bot.bridge.kind} bridge drives a Claude Code session that is "
                "already running, so there is nothing to resume.",
                ephemeral=True,
            )
            return
        try:
            found = do_resume(conversation or None)
        except BridgeError as exc:
            await interaction.response.send_message(f"Refused: {exc}", ephemeral=True)
            return
        for session in list(bot.sessions.values()):
            session.forget_conversation()
        log.warning(
            "conversation %s resumed by %s (%s)",
            found.session_id, interaction.user, getattr(interaction.user, "id", "?"),
        )
        last = f"\nLast prompt: “{found.last_prompt[:300]}”" if found.last_prompt else ""
        await interaction.response.send_message(
            f"Resumed conversation `{found.session_id}` from "
            f"<t:{int(found.modified)}:R> in `{bot.bridge.cwd}`.{last}",
            ephemeral=True,
        )

    @resume.autocomplete("conversation")
    async def resume_autocomplete(
        interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        # The labels quote prompts, so they get the same gate as the command.
        if not interaction_gate(
            bot.config.snapshot,
            getattr(interaction.guild, "id", None),
            getattr(interaction.user, "id", None),
        ):
            return []
        cwd = getattr(bot.bridge, "cwd", None)
        if cwd is None:
            return []
        saved = await asyncio.to_thread(list_conversations, cwd)
        typed = current.strip().lower()
        choices = []
        for convo in saved:
            label = conversation_label(convo, time.time())
            if typed and typed not in label.lower() and not convo.session_id.startswith(typed):
                continue
            choices.append(app_commands.Choice(name=label, value=convo.session_id))
        return choices[:_MAX_CHOICES]

    @tree.command(name="approve", description="Approve the pending Claude Code permission prompt")
    async def approve(interaction: discord.Interaction) -> None:
        if not await guard(interaction):
            return
        session = bot.session_for(interaction.guild.id)
        if session is None:
            await interaction.response.send_message("Not connected.", ephemeral=True)
            return
        pending = session.pending_permission
        if pending is None:
            await interaction.response.send_message(
                "No permission prompt is pending.", ephemeral=True
            )
            return
        await interaction.response.defer(ephemeral=True)
        log.warning(
            "permission APPROVED by %s (%s) for tool %r",
            interaction.user, getattr(interaction.user, "id", "?"), pending.tool,
        )
        try:
            message = await session.resolve_permission(PermissionDecision.APPROVE)
        except Exception as exc:
            message = f"Could not approve: {exc}"
        await interaction.followup.send(message, ephemeral=True)

    @tree.command(name="deny", description="Deny the pending Claude Code permission prompt")
    async def deny(interaction: discord.Interaction) -> None:
        if not await guard(interaction):
            return
        session = bot.session_for(interaction.guild.id)
        if session is None or session.pending_permission is None:
            await interaction.response.send_message(
                "No permission prompt is pending.", ephemeral=True
            )
            return
        await interaction.response.defer(ephemeral=True)
        try:
            message = await session.resolve_permission(PermissionDecision.DENY)
        except Exception as exc:
            message = f"Could not deny: {exc}"
        await interaction.followup.send(message, ephemeral=True)

    # -- ops -------------------------------------------------------------------

    @tree.command(name="reload", description="Reload allowlists from .env without restarting")
    async def reload(interaction: discord.Interaction) -> None:
        if not await guard(interaction):
            return
        await interaction.response.defer(ephemeral=True)
        summary = await bot.reload_config()
        await interaction.followup.send(f"Config reloaded.\n{summary}", ephemeral=True)

    @tree.command(name="status", description="Auth method, channel scope, and GPU state")
    async def status(interaction: discord.Interaction) -> None:
        if not await guard(interaction):
            return
        await interaction.response.defer(ephemeral=True)

        health = await bot.bridge.health()
        session = bot.session_for(interaction.guild.id)
        lines = [
            "**Claude Code**",
            health.describe(),
            "",
            "**Scope**",
            describe_scope(bot.config.snapshot),
            "",
            "**Models**",
            bot.asr.describe(),
            bot.tts.describe(),
            _gpu_line(),
        ]
        idle_unload = bot.config.settings.model_idle_unload_minutes
        if idle_unload > 0:
            lines.append(f"unloading after {idle_unload} min idle")
        if session is not None:
            lines += [
                "",
                "**Voice**",
                f"channel: {session.channel_id}",
                f"wake mode: {bot.config.settings.wake_mode.value}",
                f"playback active: {session.playback.active}",
                f"rate limited: {session.rate_limited}",
            ]
            dave = getattr(session.sink, "decryptor", None)
            if dave is not None:
                lines.append(f"DAVE: {dave.status.describe()}")
            report = getattr(session.sink, "diagnosis", None)
            if report is not None:
                lines += [
                    "",
                    "**Receive path**",
                    f"`{report.describe().splitlines()[0]}`",
                    report.verdict(),
                ]
            if session.pending_permission is not None:
                lines.append(
                    f"⛔ awaiting permission for `{session.pending_permission.tool}`"
                )
        else:
            lines += ["", "**Voice**", "not connected"]

        await interaction.followup.send("\n".join(lines)[:1900], ephemeral=True)


_MAX_CHOICES = 25      # Discord's limit for autocomplete results
_MAX_CHOICE_LEN = 100  # and for each choice's name and value


def complete_dirs(base: str, typed: str) -> list[str]:
    """Directory suggestions for /cd, written the way the user started typing.

    `typed` is split at its last "/": the part before it is the directory to list
    (relative to `base`, or absolute, or ~), the part after filters names by prefix,
    case-insensitively. Hidden directories show only once the prefix starts with ".".
    """
    typed = typed.strip()
    head, _, prefix = typed.rpartition("/")
    if "/" in typed:
        shown_parent = head + "/"
        parent = Path(head or "/").expanduser()
    else:
        shown_parent = ""
        parent = Path(".")
    if not parent.is_absolute():
        parent = Path(base) / parent

    suggestions: list[str] = []
    if not typed or "..".startswith(typed):
        suggestions.append("..")
    try:
        names = sorted(
            (entry.name for entry in os.scandir(parent) if entry.is_dir()),
            key=str.lower,
        )
    except OSError:
        return suggestions
    for name in names:
        if name.startswith(".") and not prefix.startswith("."):
            continue
        if not name.lower().startswith(prefix.lower()):
            continue
        choice = shown_parent + name
        if len(choice) <= _MAX_CHOICE_LEN:
            suggestions.append(choice)
        if len(suggestions) >= _MAX_CHOICES:
            break
    return suggestions


def conversation_label(convo: SavedConversation, now: float) -> str:
    """A label like `12 min ago · fix the bug in…`, within Discord's 100 characters."""
    age = max(0, now - convo.modified)
    if age < 90:
        when = "just now"
    elif age < 3600:
        when = f"{age / 60:.0f} min ago"
    elif age < 48 * 3600:
        when = f"{age / 3600:.0f} h ago"
    else:
        when = f"{age / 86400:.0f} days ago"
    prompt = convo.last_prompt or f"(no prompt) {convo.session_id[:8]}"
    label = f"{when} · {prompt}"
    if len(label) > _MAX_CHOICE_LEN:
        label = label[: _MAX_CHOICE_LEN - 1] + "…"
    return label


def _gpu_line() -> str:
    try:
        import torch
    except ImportError:
        return "GPU: torch not installed"
    if not torch.cuda.is_available():
        return "GPU: CUDA not available (running on CPU)"
    try:
        free, total = torch.cuda.mem_get_info()
        name = torch.cuda.get_device_name(0)
        return f"GPU: {name}, {free / 1e9:.1f} / {total / 1e9:.1f} GB free"
    except Exception as exc:  # pragma: no cover
        return f"GPU: CUDA available, could not read memory ({exc})"
