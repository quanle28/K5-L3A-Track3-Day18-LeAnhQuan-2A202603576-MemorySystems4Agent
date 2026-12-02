from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import math
import re

from vi_text import normalize_text, split_sentences

PROFILE_FIELDS = {
    'name': 'Tên', 'location': 'Nơi ở hiện tại',
    'profession': 'Nghề nghiệp hiện tại', 'response_style': 'Style trả lời mong muốn',
    'interests': 'Mối quan tâm kỹ thuật', 'favorite_drink': 'Đồ uống yêu thích',
    'favorite_food': 'Món ăn yêu thích', 'pet': 'Thú cưng',
}


def estimate_tokens(text: str) -> int:
    """Shared deterministic character estimate; not an actual model tokenizer."""
    return (len(text.strip()) + 3) // 4


@dataclass(frozen=True)
class ProfileCandidate:
    value: str
    confidence: float


@dataclass(frozen=True)
class MemoryDecayPolicy:
    """Opt-in forgetting measured in this user's turns, not wall-clock time."""
    half_life_turns: int | None = None
    min_strength: float = 0.3
    protected_fields: tuple[str, ...] = ('name',)

    def __post_init__(self) -> None:
        if self.half_life_turns is not None and (
                type(self.half_life_turns) is not int or self.half_life_turns < 1):
            raise ValueError('half_life_turns must be a positive integer or None')
        if not math.isfinite(self.min_strength) or not 0 < self.min_strength <= 1:
            raise ValueError('min_strength must be in (0, 1]')
        if not set(self.protected_fields).issubset(PROFILE_FIELDS):
            raise ValueError('Unknown protected profile field')

    def strength(self, confidence: float, idle_turns: int) -> float:
        if self.half_life_turns is None:
            return confidence
        return confidence * 2 ** (-max(0, idle_turns) / self.half_life_turns)

    def as_dict(self) -> dict:
        return {'half_life_turns': self.half_life_turns, 'min_strength': self.min_strength,
                'protected_fields': list(self.protected_fields)}


@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # Injective encoding also avoids case collisions on Windows.
        if not isinstance(user_id, str) or not user_id or len(user_id.encode('utf-8')) > 100:
            raise ValueError('User ID must contain 1–100 UTF-8 bytes')
        if any(c in user_id for c in ('/', '\\', ':', '\x00')) or user_id in {'.', '..'}:
            raise ValueError('Unsafe user ID')
        path = Path(self.root_dir) / ('u-' + user_id.encode('utf-8').hex()) / 'User.md'
        if not path.resolve().is_relative_to(Path(self.root_dir).resolve()):
            raise ValueError('Profile path escapes root')
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding='utf-8') if path.exists() else ''

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8', newline='')
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        text = self.read_text(user_id)
        if not search_text or search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_facts(self.read_text(user_id))

    def update_facts(self, user_id: str, updates: dict[str, str]) -> None:
        if updates:
            text = self.read_text(user_id)
            facts = parse_facts(text)
            facts.update(updates)
            notes = [line for line in text.splitlines()
                     if not line.startswith('- fact:') and line != '# User profile']
            self.write_text(user_id, '# User profile\n' + serialize_facts(facts)
                            + ('\n' + '\n'.join(notes) if notes else ''))

    def apply_turn(self, user_id: str, updates: dict[str, ProfileCandidate],
                   policy_override: MemoryDecayPolicy | None = None) -> list[str]:
        """Confirm accepted facts, then expire idle ones. Persist the logical clock.

        Reads/questions never confirm a fact. Disabling decay pauses its clock.
        A stored policy survives an agent restart. Legacy profiles bootstrap at
        the current turn when decay is first enabled; default core has no metadata.
        """
        text = self.read_text(user_id)
        metadata = {}
        for line in text.splitlines():
            if line.startswith('- memory:'):
                metadata = json.loads(line[len('- memory:'):])
        if policy_override is None and not metadata:
            self.update_facts(user_id, {key: item.value for key, item in updates.items()})
            return []
        policy = policy_override or MemoryDecayPolicy(**metadata['policy'])
        tick = metadata.get('tick', 0) + (policy.half_life_turns is not None)
        facts = parse_facts(text)
        records = {key: value for key, value in metadata.get('facts', {}).items() if key in facts}
        for key in facts:
            records.setdefault(key, {'confirmed': tick, 'confidence': 0.95})
        for key, item in updates.items():
            facts[key] = item.value
            records[key] = {'confirmed': tick, 'confidence': item.confidence}
        expired = []
        if policy.half_life_turns is not None:
            for key, record in list(records.items()):
                if key not in policy.protected_fields and policy.strength(
                        record['confidence'], tick - record['confirmed']) < policy.min_strength:
                    expired.append(key)
                    del facts[key]
                    del records[key]
        notes = [line for line in text.splitlines()
                 if not line.startswith(('- fact:', '- memory:')) and line != '# User profile']
        metadata = {'tick': tick, 'policy': policy.as_dict(), 'facts': records}
        self.write_text(user_id, '# User profile\n' + serialize_facts(facts)
                        + '\n- memory:' + json.dumps(metadata, ensure_ascii=False, sort_keys=True)
                        + ('\n' + '\n'.join(notes) if notes else ''))
        return sorted(expired)


def serialize_facts(facts: dict[str, str]) -> str:
    return '\n'.join('- fact:' + json.dumps([key, value], ensure_ascii=False)
                     for key, value in sorted(facts.items()))


def parse_facts(text: str) -> dict[str, str]:
    facts = {}
    for line in text.splitlines():
        if line.startswith('- fact:'):
            try:
                key, value = json.loads(line[len('- fact:'):])
            except (ValueError, TypeError):
                continue
            if key in PROFILE_FIELDS and isinstance(value, str):
                facts[key] = value
    return facts


def _extract_profile_assertions(message: str) -> dict[str, str]:
    """Extract first-person assertions; ignore questions, negation and hypotheses.

    Later positive clauses replace older values. Rules never read expected answers.
    """
    facts = {}
    subject = r'\b(?:mình|tôi|tớ|em)\b'
    patterns = {
        'name': rf'(?:{subject}\s+tên(?:\s+là)?|tên\s+{subject}\s+là)\s+(.+)',
        'location': rf'(?:{subject}\s+(?:(?:hiện(?:\s+tại)?|vẫn|đang|giờ)\s+)*(?:chuyển\s+sang\s+)?(?:sống\s+ở|ở|làm\s+việc\s+ở)|\bhiện\s+ở|\bnơi ở hiện tại là)\s+(.+)',
        'profession': rf'(?:{subject}\s+(?:đang\s+|vẫn\s+)?làm(?:\s+nghề)?|^đang\s+làm|nghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+{subject})?\s+(?:(?:thì\s+)?vẫn\s+)?là|giờ\s+(?:{subject}\s+)?chuyển\s+sang)\s+(.+)',
        'favorite_drink': r'đồ\s+uống\s+yêu\s+thích(?:\s+của\s+\w+)?\s+là\s+(.+)',
        'favorite_food': r'món\s+ăn\s+yêu\s+thích(?:\s+của\s+\w+)?\s+là\s+(.+)',
        'pet': rf'{subject}\s+nuôi\s+(?:một\s+)?(?:bé\s+|con\s+)?(.+)',
        'interests': rf'{subject}\s+(?:vẫn\s+)?(?:đang\s+)?(?:thích|quan\s+tâm(?:\s+nhiều)?\s+(?:đến|tới))\s+(.+)',
    }
    for sentence in split_sentences(message):
        if '?' in sentence or re.search(r'\b(?:nếu|giả sử|có thể|không biết|hỏi|nhắc lại)\b', sentence, re.I):
            continue
        for clause in re.split(r'[,;:]|\b(?:chứ|nhưng|và|dù|bởi vì)\b', sentence, flags=re.I):
            clause = clause.strip(' .!"“”')
            if re.search(r'\b(?:không|chưa|đừng|đùa|hay là|lúc đầu|trước đó)\b', clause, re.I):
                continue
            for key, pattern in patterns.items():
                match = re.search(pattern, clause, re.I)
                if not match:
                    continue
                value = re.split(r'\s+(?:cho|để|chứ|mỗi ngày|trong giai đoạn|vài tháng|thì|nữa|nhé|như cũ)\b',
                                 match.group(1), maxsplit=1, flags=re.I)[0].strip(' .!"“”')
                if key == 'location' and not re.search(rf'{subject}|\bhiện\b|\bgiờ\b', clause, re.I):
                    continue
                if key == 'location' and re.search(r'^(?:đây|đó|đấy|quán|công việc|hiện tại)\b|hôm nay|đi họp', value, re.I):
                    continue
                if key == 'profession' and re.search(r'^(?:việc|sống|ở|code|sạch|rõ|thế nào)\b', value, re.I):
                    continue
                if value and not re.search(r'\b(?:gì|đâu|không|thông tin|cách|kiểu|markdown)\b', value, re.I):
                    facts[key] = normalize_text(value)
        # Preserve a complete interest list, including commas and conjunctions.
        interest = re.search(patterns['interests'], sentence, re.I)
        if interest and not re.search(r'\b(?:không|đùa)\b', sentence, re.I):
            value = interest.group(1).strip(' .!')
            if not re.search(r'^(?:cách|kiểu|tin|các câu|so sánh)|\b(?:vì|hơn là|markdown)\b', value, re.I):
                facts['interests'] = value
        lower = sentence.casefold()
        if ('trả lời' in lower or 'style' in lower) and re.search(
                rf'{subject}\s+(?:vẫn\s+)?(?:muốn|thích)|hãy trả lời|khi bạn trả lời', sentence, re.I):
            style = []
            if re.search(r'ngắn|gọn', lower):
                style.append('ngắn gọn')
            bullets = re.search(r'\b(\d+)\s+bullet', lower)
            if bullets:
                style.append(bullets.group(1) + ' bullet')
            elif 'bullet' in lower:
                style.append('bullet')
            if 'ví dụ' in lower:
                style.append('có ví dụ thực tế / thực chiến')
            if 'trade-off' in lower:
                style.append('so sánh trade-off')
            if style:
                facts['response_style'] = ', '.join(style)
    return facts


def extract_profile_candidates(message: str) -> dict[str, ProfileCandidate]:
    """Rule-based confidence, not calibrated probability: direct=.95, hedged=.45.

    Scoring is local to a sentence so one tentative claim does not weaken an
    unrelated certain claim. Questions/negations still yield no candidates.
    """
    candidates = {}
    for sentence in split_sentences(message):
        tentative = re.search(r'\b(?:có lẽ|hình như|chắc là|có vẻ|tạm đoán)\b', sentence, re.I)
        confidence = 0.45 if tentative else 0.95
        for key, value in _extract_profile_assertions(sentence).items():
            # Within one message, a later guess must not erase a clear assertion.
            # Among equally reliable assertions, the latest correction wins.
            if key not in candidates or confidence >= candidates[key].confidence:
                candidates[key] = ProfileCandidate(value, confidence)
    return candidates


def extract_profile_updates(message: str) -> dict[str, str]:
    """Required interface: confidently asserted facts at the default .7 threshold."""
    return {key: item.value for key, item in extract_profile_candidates(message).items()
            if item.confidence >= 0.7}


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Keep stable facts and bounded episodic notes; carry previous facts forward.

    Episodic text is deliberately lossy; the full transcript is never retained.
    """
    facts, notes = {}, []
    for message in messages:
        content = message['content']
        if message['role'] == 'summary':
            facts.update(parse_facts(content))
            notes.extend(line[8:] for line in content.splitlines() if line.startswith('- note: '))
        elif message['role'] == 'user':
            facts.update(extract_profile_updates(content))
            for sentence in split_sentences(content):
                note = normalize_text(sentence)[:140]
                if note and note not in notes:
                    notes.append(note)
    notes = list(dict.fromkeys(notes))[-max_items:] if max_items > 0 else []
    return '\n'.join(part for part in (serialize_facts(facts),
                    '\n'.join('- note: ' + note for note in notes)) if part) or 'Lịch sử đã được nén.'


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.threshold_tokens <= 0 or self.keep_messages < 1:
            raise ValueError('threshold_tokens and keep_messages must be positive')

    def append(self, thread_id: str, role: str, content: str) -> None:
        ctx = self.state.setdefault(thread_id, {'messages': [], 'summary': '', 'compactions': 0})
        ctx['messages'].append({'role': role, 'content': content})
        load = estimate_tokens(ctx['summary']) + sum(estimate_tokens(m['content']) for m in ctx['messages'])
        if load > self.threshold_tokens and len(ctx['messages']) > self.keep_messages:
            older = ctx['messages'][:-self.keep_messages]
            ctx['summary'] = summarize_messages([
                {'role': 'summary', 'content': ctx['summary']}, *older])
            ctx['messages'] = ctx['messages'][-self.keep_messages:]
            ctx['compactions'] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        ctx = self.state.get(thread_id, {'messages': [], 'summary': '', 'compactions': 0})
        return {**ctx, 'messages': [dict(message) for message in ctx['messages']]}

    def compaction_count(self, thread_id: str) -> int:
        return self.state.get(thread_id, {}).get('compactions', 0)


def offline_response(facts: dict[str, str], message: str) -> str:
    """Answer requested profile fields using only available memory."""
    text = normalize_text(message).casefold()
    query = '?' in text or any(x in text for x in ('nhắc lại', 'tóm tắt', 'nhớ lại', 'mình là ai'))
    if not query:
        return 'Tôi đã ghi nhận thông tin bạn chia sẻ.'
    requested = []
    hints = {
        'name': ('tên', 'là ai'), 'location': ('ở đâu', 'nơi ở', 'đang ở', 'đang sống', 'còn ở', 'có sống'),
        'profession': ('nghề', 'làm gì'), 'response_style': ('style', 'trả lời'),
        'interests': ('quan tâm', 'kỹ thuật'), 'favorite_drink': ('đồ uống', 'uống'),
        'favorite_food': ('món ăn',), 'pet': ('nuôi', 'thú cưng'),
    }
    for key, keywords in hints.items():
        if any(keyword in text for keyword in keywords):
            requested.append(key)
    if 'tóm tắt' in text or 'là ai' in text:
        requested = list(PROFILE_FIELDS)
    known = [f'{PROFILE_FIELDS[key]}: {facts[key]}' for key in requested if key in facts]
    return '; '.join(known) + '.' if known else 'Tôi chưa có thông tin để trả lời câu hỏi này.'
