from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from config import LabConfig, load_config
from memory_store import (CompactMemoryManager, MemoryDecayPolicy, UserProfileStore,
                          estimate_tokens, extract_profile_candidates, offline_response)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Recent messages + compact thread summary + durable per-user profile."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        if not math.isfinite(self.config.confidence_threshold) or not 0 <= self.config.confidence_threshold <= 1:
            raise ValueError('confidence_threshold must be in [0, 1]')
        self.decay_policy: MemoryDecayPolicy | None = None
        self.profile_store = UserProfileStore(self.config.state_dir / 'profiles')
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_users: dict[str, str] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self.profile_store.path_for(user_id)
        owner = self.thread_users.setdefault(thread_id, user_id)
        if owner != user_id:
            raise ValueError('Thread belongs to a different user; use a fresh thread ID')
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def configure_memory_decay(self, half_life_turns: int | None,
                               min_strength: float = 0.3,
                               protected_fields: tuple[str, ...] = ('name',)) -> None:
        """Opt in on subsequent user turns; None explicitly pauses forgetting.

        Policy and per-user counters are saved in User.md, without changing the
        supplied LabConfig interface. Existing core runs leave decay disabled.
        """
        self.decay_policy = MemoryDecayPolicy(half_life_turns, min_strength, protected_fields)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        candidates = extract_profile_candidates(message)
        accepted = {key: item for key, item in candidates.items()
                    if item.confidence >= self.config.confidence_threshold}
        expired = self.profile_store.apply_turn(user_id, accepted, self.decay_policy)
        self.compact_memory.append(thread_id, 'user', message)
        prompt = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, 'assistant', response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt
        return {'response': response, 'prompt_tokens': prompt, 'mode': 'offline',
                'accepted_profile_fields': sorted(accepted),
                'rejected_profile_fields': sorted(set(candidates) - set(accepted)),
                'expired_profile_fields': expired}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(thread_id)
        return (estimate_tokens(self.profile_store.read_text(user_id))
                + estimate_tokens(ctx['summary'])
                + sum(estimate_tokens(item['content']) for item in ctx['messages']))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        # Profile is authoritative for stable facts: a rejected/expired fact must
        # not reappear from an older summary or a still-recent user assertion.
        return offline_response(self.profile_store.facts(user_id), message)

    def _maybe_build_langchain_agent(self):
        """Live extension is outside the required offline implementation."""
        return None
