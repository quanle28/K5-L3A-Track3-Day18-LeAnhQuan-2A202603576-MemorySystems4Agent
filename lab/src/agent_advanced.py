from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (CompactMemoryManager, UserProfileStore, estimate_tokens,
                          extract_profile_updates, offline_response, parse_facts)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Recent messages + compact thread summary + durable per-user profile."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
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

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        self.profile_store.update_facts(user_id, extract_profile_updates(message))
        self.compact_memory.append(thread_id, 'user', message)
        prompt = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, 'assistant', response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt
        return {'response': response, 'prompt_tokens': prompt, 'mode': 'offline'}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(thread_id)
        return (estimate_tokens(self.profile_store.read_text(user_id))
                + estimate_tokens(ctx['summary'])
                + sum(estimate_tokens(item['content']) for item in ctx['messages']))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        ctx = self.compact_memory.context(thread_id)
        facts = parse_facts(ctx['summary'])
        for item in ctx['messages']:
            if item['role'] == 'user':
                facts.update(extract_profile_updates(item['content']))
        # The persistent profile has the latest corrections across ALL threads.
        facts.update(self.profile_store.facts(user_id))
        return offline_response(facts, message)

    def _maybe_build_langchain_agent(self):
        """Live extension is outside the required offline implementation."""
        return None
