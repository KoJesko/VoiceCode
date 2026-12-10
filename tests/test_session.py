"""The voice session's safety-critical behaviour.

These are the paths where a bug is expensive rather than annoying: answering a
permission prompt without a human, retry-storming a rate limit against the
shared subscription pool, or talking over someone. They had no coverage.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from voicecode.audio.turn import TurnEvent, TurnEventKind, Utterance
from voicecode.bridge.base import BridgeEvent, EventKind, PermissionDecision
from voicecode.config import AllowlistSnapshot, ConfigStore, Settings, WakeMode
from voicecode.discord_app import session as session_module
from voicecode.discord_app.session import VoiceSession

GUILD, VOICE, TEXT, USER = 1, 2, 5, 3


def snapshot() -> AllowlistSnapshot:
    return AllowlistSnapshot(
        frozenset({GUILD}), frozenset({VOICE}), frozenset({USER}), {VOICE: TEXT}, False, 0
    )


class FakeVoiceClient:
    def __init__(self):
        self.guild = type("G", (), {"id": GUILD, "get_member": lambda self, i: None})()
        self.channel = type("C", (), {"id": VOICE, "name": "dev"})()
        self.playing = False
        self.stop_calls = 0
        self.listening = True

    def is_connected(self):
        return True

    def is_listening(self):
        return self.listening

    def is_playing(self):
        return self.playing

    def play(self, source, after=None):
        self.playing = True

    def stop(self):
        # Mirrors VoiceRecvClient.stop(), which is stop_playing() +
        # stop_listening(). Calling this for a barge-in is the bug.
        self.playing = False
        self.listening = False
        self.stop_calls += 1

    def stop_playing(self):
        self.playing = False
        self.stop_calls += 1

    async def disconnect(self, force=False):
        self.playing = False


class FakeASR:
    name = "fake"

    def __init__(self, text="fix the bug"):
        self.text = text
        self.calls = 0

    def transcribe(self, audio):
        from voicecode.asr.base import Transcript

        self.calls += 1
        return Transcript(self.text, 1.0, self.name)

    def describe(self):
        return "fake asr"


class FakeTTS:
    enabled = True

    def synthesize(self, text):
        from voicecode.tts.kokoro_engine import Speech

        return Speech(np.zeros(2400, dtype=np.float32), 100.0, 1.0)

    def describe(self):
        return "fake tts"


class FakeMirror:
    def __init__(self):
        self.sent = []

    async def send(self, g, c, content):
        self.sent.append(content)
        return True

    async def transcript(self, g, c, speaker, text):
        self.sent.append(f"transcript:{text}")
        return True

    async def claude_output(self, g, c, text):
        self.sent.append(f"output:{text}")
        return True

    async def notice(self, g, c, text):
        self.sent.append(f"notice:{text}")
        return True


class FakeBridge:
    kind = "fake"

    def __init__(self, events):
        self.events = events
        self.sends = []
        self.decisions = []
        self.interrupts = 0

    async def send(self, text):
        self.sends.append(text)
        for event in self.events:
            yield event

    async def interrupt(self):
        self.interrupts += 1

    async def respond_to_permission(self, decision):
        self.decisions.append(decision)

    async def health(self):
        from voicecode.bridge.base import BridgeHealth

        return BridgeHealth(self.kind, "fake", True)

    async def close(self):
        pass


def build(events, *, asr_text="fix the bug", wake_mode=WakeMode.ALWAYS):
    store = ConfigStore(settings=Settings(wake_mode=wake_mode))
    store.replace_snapshot(snapshot())
    bridge = FakeBridge(events)
    mirror = FakeMirror()
    session = VoiceSession(
        bot=None,
        voice_client=FakeVoiceClient(),
        config=store,
        asr=FakeASR(asr_text),
        tts=FakeTTS(),
        bridge=bridge,
        mirror=mirror,
    )
    return session, bridge, mirror


def utterance_event(user_id=USER):
    return TurnEvent(
        TurnEventKind.UTTERANCE,
        user_id,
        utterance=Utterance(
            user_id, np.zeros(16000, dtype=np.float32), 1000.0, time.perf_counter()
        ),
    )


# -- permission latch ---------------------------------------------------------

PERMISSION = BridgeEvent(
    EventKind.PERMISSION, "needs permission", {"tool": "Bash", "prompt": "run rm -rf?"}
)


async def test_permission_latches_the_session():
    session, _, _ = build([PERMISSION])
    await session.on_utterance(utterance_event())
    assert session.pending_permission is not None
    assert session.pending_permission.tool == "Bash"


async def test_speech_while_latched_is_refused_not_sent():
    """The whole point: nothing spoken can answer a permission prompt."""
    session, bridge, mirror = build([PERMISSION])
    await session.on_utterance(utterance_event())
    assert len(bridge.sends) == 1

    session.asr.text = "yes"
    await session.on_utterance(utterance_event())

    assert len(bridge.sends) == 1, "a spoken 'yes' reached the bridge"
    assert bridge.decisions == [], "a spoken 'yes' resolved the prompt"
    assert session.pending_permission is not None
    assert any("approve" in m.lower() for m in mirror.sent)


@pytest.mark.parametrize("spoken", ["yes", "yeah do it", "approve", "1", "go ahead"])
async def test_no_spoken_phrase_releases_the_latch(spoken):
    session, bridge, _ = build([PERMISSION])
    await session.on_utterance(utterance_event())
    session.asr.text = spoken
    await session.on_utterance(utterance_event())
    assert session.pending_permission is not None
    assert bridge.decisions == []


async def test_explicit_approve_resolves_and_forwards():
    session, bridge, _ = build([PERMISSION])
    await session.on_utterance(utterance_event())
    message = await session.resolve_permission(PermissionDecision.APPROVE)
    assert bridge.decisions == [PermissionDecision.APPROVE]
    assert session.pending_permission is None
    assert "Bash" in message


async def test_explicit_deny_resolves_without_granting():
    session, bridge, _ = build([PERMISSION])
    await session.on_utterance(utterance_event())
    await session.resolve_permission(PermissionDecision.DENY)
    assert bridge.decisions == [PermissionDecision.DENY]
    assert session.pending_permission is None


async def test_resolving_nothing_is_a_no_op():
    session, bridge, _ = build([])
    assert "No permission" in await session.resolve_permission(PermissionDecision.APPROVE)
    assert bridge.decisions == []


# -- rate limit breaker -------------------------------------------------------

RATE_LIMIT = BridgeEvent(
    EventKind.RATE_LIMIT, "usage limit reached", {"retry_delay_ms": 600_000}
)


async def test_rate_limit_opens_the_breaker():
    session, _, _ = build([RATE_LIMIT])
    await session.on_utterance(utterance_event())
    assert session.rate_limited


async def test_breaker_refuses_turns_without_contacting_claude():
    """A rate limit must not become a retry storm against the shared pool."""
    session, bridge, _ = build([RATE_LIMIT])
    await session.on_utterance(utterance_event())
    assert len(bridge.sends) == 1

    for _ in range(5):
        await session.on_utterance(utterance_event())

    assert len(bridge.sends) == 1, "retried while rate limited"


async def test_breaker_uses_the_structured_window():
    session, _, _ = build([RATE_LIMIT])
    await session.on_utterance(utterance_event())
    assert 590 < session._rate_limit.remaining_s() / 60 * 60 <= 600


async def test_breaker_falls_back_when_no_window_is_given():
    """The tmux bridge never supplies a delay; back off anyway."""
    session, _, _ = build([BridgeEvent(EventKind.RATE_LIMIT, "limit", {"heuristic": True})])
    await session.on_utterance(utterance_event())
    assert session.rate_limited
    assert session._rate_limit.remaining_s() > 60


# -- barge-in -----------------------------------------------------------------

async def test_barge_in_stops_playback():
    session, _, _ = build([])
    session.playback.start(session.voice_client)
    session.voice_client.playing = True
    await session.on_speech_start(USER)
    assert session.voice_client.stop_calls == 1


async def test_barge_in_when_idle_is_harmless():
    session, _, _ = build([])
    await session.on_speech_start(USER)
    assert session.voice_client.stop_calls == 0


# -- scoping and gating -------------------------------------------------------

async def test_turn_from_a_non_allowlisted_user_is_dropped():
    session, bridge, _ = build([])
    await session.on_utterance(utterance_event(user_id=999))
    assert bridge.sends == []


async def test_empty_transcript_does_not_reach_the_bridge():
    session, bridge, _ = build([], asr_text="   ")
    await session.on_utterance(utterance_event())
    assert bridge.sends == []


async def test_wakeword_mode_suppresses_unprefixed_speech():
    session, bridge, _ = build([], asr_text="fix the bug", wake_mode=WakeMode.WAKEWORD)
    await session.on_utterance(utterance_event())
    assert bridge.sends == []


async def test_wakeword_mode_strips_the_wake_word():
    session, bridge, _ = build([], asr_text="Claude, fix the bug", wake_mode=WakeMode.WAKEWORD)
    await session.on_utterance(utterance_event())
    assert bridge.sends == ["fix the bug"]


async def test_ptt_mode_gates_on_the_toggle():
    session, bridge, _ = build([], wake_mode=WakeMode.PTT)
    await session.on_utterance(utterance_event())
    assert bridge.sends == []
    session.set_ptt(True)
    await session.on_utterance(utterance_event())
    assert bridge.sends == ["fix the bug"]


# -- normal turn --------------------------------------------------------------

async def test_prose_turn_mirrors_transcript_and_output():
    session, bridge, mirror = build(
        [BridgeEvent(EventKind.PROSE, "Fixed it."), BridgeEvent(EventKind.DONE, "")]
    )
    await session.on_utterance(utterance_event())
    assert bridge.sends == ["fix the bug"]
    assert any(m.startswith("transcript:") for m in mirror.sent)
    assert any("Fixed it." in m for m in mirror.sent)


async def test_tool_noise_is_mirrored_but_never_spoken():
    session, _, mirror = build([
        BridgeEvent(EventKind.RAW, "[Bash] rm -rf build"),
        BridgeEvent(EventKind.PROSE, "Done."),
        BridgeEvent(EventKind.DONE, ""),
    ])
    spoken = []
    original = session.tts.synthesize
    session.tts.synthesize = lambda t: (spoken.append(t), original(t))[1]

    await session.on_utterance(utterance_event())

    assert any("rm -rf build" in m for m in mirror.sent), "tool output missing from mirror"
    assert not any("rm -rf" in s for s in spoken), "tool output was spoken aloud"


async def test_bridge_error_is_reported_not_swallowed():
    session, _, mirror = build([BridgeEvent(EventKind.ERROR, "claude exited 1")])
    await session.on_utterance(utterance_event())
    assert any("claude exited 1" in m for m in mirror.sent)


# -- speaking over a running turn ------------------------------------------------

class BlockingBridge(FakeBridge):
    """Streams one sentence, then hangs until interrupted, like a long Claude turn."""

    def __init__(self):
        super().__init__([])
        self.started = asyncio.Event()
        self._released = asyncio.Event()

    async def send(self, text):
        self.sends.append(text)
        if len(self.sends) == 1:
            yield BridgeEvent(EventKind.PROSE, "Working on it.")
            self.started.set()
            await self._released.wait()
            yield BridgeEvent(EventKind.PROSE, "This must never be spoken.")
        else:
            yield BridgeEvent(EventKind.PROSE, "Switched.")
        yield BridgeEvent(EventKind.DONE, "")

    async def interrupt(self):
        self.interrupts += 1
        self._released.set()


async def test_speaking_over_a_turn_interrupts_it_and_sends_the_new_prompt():
    session, _, mirror = build([])
    bridge = BlockingBridge()
    session.bridge = bridge
    spoken = []
    original = session.tts.synthesize
    session.tts.synthesize = lambda t: (spoken.append(t), original(t))[1]

    first = asyncio.create_task(session._handle_prompt("first", session_module.TurnTimer()))
    await asyncio.wait_for(bridge.started.wait(), 1)
    await asyncio.wait_for(session._handle_prompt("second", session_module.TurnTimer()), 1)
    await asyncio.wait_for(first, 1)

    assert bridge.interrupts == 1
    assert bridge.sends == ["first", "second"]
    assert not any("never be spoken" in s for s in spoken)
    assert any("Switched." in s for s in spoken)
    assert not any("Busy" in m for m in mirror.sent), "busy notice should be gone"
    assert any("Interrupted" in m for m in mirror.sent)


async def start_blocking_turn(session):
    bridge = BlockingBridge()
    session.bridge = bridge
    task = asyncio.create_task(session._handle_prompt("first", session_module.TurnTimer()))
    await asyncio.wait_for(bridge.started.wait(), 1)
    return bridge, task


async def test_confirmed_speech_interrupts_the_turn_before_the_utterance_ends():
    session, _, mirror = build([])
    bridge, first = await start_blocking_turn(session)

    await session.on_speech_confirmed(USER)
    await asyncio.wait_for(first, 1)

    assert bridge.interrupts == 1
    assert bridge.sends == ["first"], "nothing is sent until the utterance is transcribed"
    assert any("Interrupted" in m for m in mirror.sent)


async def test_confirmed_speech_when_idle_does_nothing():
    session, bridge, _ = build([])
    await session.on_speech_confirmed(USER)
    assert bridge.interrupts == 0


async def test_confirmed_speech_from_a_stranger_does_not_interrupt():
    session, _, _ = build([])
    bridge, first = await start_blocking_turn(session)

    await session.on_speech_confirmed(999)

    assert bridge.interrupts == 0
    bridge._released.set()
    await asyncio.wait_for(first, 1)


async def test_wakeword_mode_waits_for_the_transcript():
    """Speech not addressed to the bot must not kill its work."""
    session, _, _ = build([], wake_mode=WakeMode.WAKEWORD)
    bridge, first = await start_blocking_turn(session)

    await session.on_speech_confirmed(USER)

    assert bridge.interrupts == 0
    bridge._released.set()
    await asyncio.wait_for(first, 1)


async def test_interrupted_turn_then_prompt_sends_only_the_new_prompt():
    session, _, _ = build([])
    bridge, first = await start_blocking_turn(session)

    await session.on_speech_confirmed(USER)
    await asyncio.wait_for(session._handle_prompt("second", session_module.TurnTimer()), 1)
    await asyncio.wait_for(first, 1)

    assert bridge.sends == ["first", "second"]
    assert bridge.interrupts == 1


async def test_only_the_newest_of_several_queued_prompts_is_sent():
    session, _, _ = build([])
    bridge = BlockingBridge()
    session.bridge = bridge

    first = asyncio.create_task(session._handle_prompt("first", session_module.TurnTimer()))
    await asyncio.wait_for(bridge.started.wait(), 1)
    second = asyncio.create_task(session._handle_prompt("second", session_module.TurnTimer()))
    third = asyncio.create_task(session._handle_prompt("third", session_module.TurnTimer()))
    await asyncio.wait_for(asyncio.gather(first, second, third), 1)

    assert bridge.sends == ["first", "third"]


# -- idle auto-leave ------------------------------------------------------------

class FakeBot:
    def __init__(self):
        self.left = []
        self.joined = []

    async def leave_guild_voice(self, guild_id, reason=""):
        self.left.append((guild_id, reason))
        return True

    async def join_channel(self, channel):
        self.joined.append(channel)
        return None


def build_with_bot(idle_leave_minutes):
    store = ConfigStore(settings=Settings(idle_leave_minutes=idle_leave_minutes))
    store.replace_snapshot(snapshot())
    bot = FakeBot()
    session = VoiceSession(
        bot=bot,
        voice_client=FakeVoiceClient(),
        config=store,
        asr=FakeASR(),
        tts=FakeTTS(),
        bridge=FakeBridge([]),
        mirror=FakeMirror(),
    )
    return session, bot


async def test_utterance_resets_idle_activity():
    session, _, _ = build([])
    session._last_activity_at = 0.0
    await session.on_utterance(utterance_event())
    assert session._last_activity_at > 0.0


async def test_idle_watch_leaves_after_the_configured_minutes(monkeypatch):
    monkeypatch.setattr(session_module, "_IDLE_CHECK_INTERVAL_S", 0.01)
    session, bot = build_with_bot(idle_leave_minutes=1)
    session._last_activity_at = time.time() - 61  # already past the 1-minute limit

    session.start_idle_watch()
    await asyncio.sleep(0.05)

    assert bot.left == [(GUILD, "no activity for 1 min")]


async def test_idle_watch_does_not_fire_before_the_threshold(monkeypatch):
    monkeypatch.setattr(session_module, "_IDLE_CHECK_INTERVAL_S", 0.01)
    session, bot = build_with_bot(idle_leave_minutes=30)  # last_activity_at is "now"

    session.start_idle_watch()
    await asyncio.sleep(0.05)
    session._idle_task.cancel()

    assert bot.left == []


async def test_idle_watch_disabled_by_default(monkeypatch):
    monkeypatch.setattr(session_module, "_IDLE_CHECK_INTERVAL_S", 0.01)
    session, bot = build_with_bot(idle_leave_minutes=0)
    session._last_activity_at = time.time() - 10_000

    session.start_idle_watch()
    await asyncio.sleep(0.05)
    session._idle_task.cancel()

    assert bot.left == []


async def test_idle_watch_never_fires_mid_turn(monkeypatch):
    """A turn in progress must never be cut off, even past the idle threshold."""
    monkeypatch.setattr(session_module, "_IDLE_CHECK_INTERVAL_S", 0.01)
    session, bot = build_with_bot(idle_leave_minutes=1)
    session._last_activity_at = time.time() - 61

    async with session._turn_lock:
        session.start_idle_watch()
        await asyncio.sleep(0.05)

    assert bot.left == [], "left mid-turn"
    session._idle_task.cancel()


# -- dead receive pipeline ----------------------------------------------------
#
# PacketRouter.run() calls stop_listening() in its finally clause, so a crash in
# the receive path leaves a connected-but-deaf bot with nothing in the log.
# is_listening() is the only in-process signal.


async def test_deaf_session_schedules_a_rejoin():
    session, bot = build_with_bot(0)
    session.sink = object()  # attached, so the session believes it is listening
    session.voice_client.listening = False

    assert await session._recover_if_deaf() is True
    await asyncio.sleep(0)  # let the detached rejoin task run
    assert bot.left == [(GUILD, "audio receiver died")]
    assert [getattr(c, "id", None) for c in bot.joined] == [VOICE]


async def test_listening_session_is_left_alone():
    session, bot = build_with_bot(0)
    session.sink = object()

    assert await session._recover_if_deaf() is False
    assert bot.left == [] and bot.joined == []


async def test_session_without_a_sink_is_not_treated_as_deaf():
    """Before the sink is attached there is nothing to be deaf with."""
    session, bot = build_with_bot(0)
    session.voice_client.listening = False

    assert await session._recover_if_deaf() is False
    assert bot.left == []


async def test_barge_in_does_not_stop_listening():
    """Barge-in must not deafen the bot.

    VoiceRecvClient.stop() is overridden to stop playing AND receiving, so
    calling it to cancel playback tore down the receive pipeline on every
    interruption: connected, still able to speak, permanently deaf.
    """
    session, _, _ = build([])
    session.playback.start(session.voice_client)
    session.voice_client.playing = True

    await session.on_speech_start(USER)

    assert session.voice_client.playing is False
    assert session.voice_client.listening is True


async def test_cd_clears_the_permission_latch_and_the_retry():
    """After /cd, /approve must not re-run the old prompt in the new directory."""
    session, _, _ = build([PERMISSION])
    await session.on_utterance(utterance_event())
    assert session.pending_permission is not None

    session.forget_conversation()

    assert session.pending_permission is None
    assert session._last_prompt is None
