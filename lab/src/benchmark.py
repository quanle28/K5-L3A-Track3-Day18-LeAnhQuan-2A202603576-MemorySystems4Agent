from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import json
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError('Dataset must be a list of conversations')
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized = unicodedata.normalize('NFC', answer).casefold()
    count = sum(unicodedata.normalize('NFC', value).casefold() in normalized for value in expected)
    return 1.0 if count == len(expected) else 0.5 if count else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """4 * recall + 0.5 * nonempty + 0.5 * concise (1–500 characters).

    This lexical/format heuristic cannot detect contradictions or semantic quality.
    """
    text = answer.strip()
    return 4 * recall_points(answer, expected) + 0.5 * bool(text) + 0.5 * (0 < len(text) <= 500)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {conv['user_id'] for conv in conversations}
    before = sum(agent.memory_file_size(user) for user in users)
    threads, recalls, qualities = [], [], []
    for index, conversation in enumerate(conversations):
        thread = f'train-{index}'
        threads.append(thread)
        for message in conversation['turns']:
            agent.reply(conversation['user_id'], thread, message)
        for q_index, question in enumerate(conversation.get('recall_questions', [])):
            recall_thread = f'recall-{index}-{q_index}'
            threads.append(recall_thread)
            answer = agent.reply(conversation['user_id'], recall_thread, question['question'])['response']
            recalls.append(recall_points(answer, question['expected_contains']))
            qualities.append(heuristic_quality(answer, question['expected_contains']))
    return BenchmarkRow(
        agent_name,
        sum(agent.token_usage(t) for t in threads),
        sum(agent.prompt_token_usage(t) for t in threads),
        sum(recalls) / len(recalls) if recalls else 0.0,
        sum(qualities) / len(qualities) if qualities else 0.0,
        sum(agent.memory_file_size(user) for user in users) - before,
        sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = ['Agent', 'Agent tokens only', 'Prompt tokens processed', 'Cross-session recall',
               'Response quality', 'Memory growth (bytes)', 'Compactions']
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in rows:
        values = [row.agent_name, row.agent_tokens_only, row.prompt_tokens_processed,
                  f'{row.recall_score:.4f}', f'{row.response_quality:.4f}', row.memory_growth_bytes, row.compactions]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    return '\n'.join(lines)


def main() -> None:
    # Load config INSIDE temporary state too: never create/delete the user's state.
    with TemporaryDirectory(prefix='memory-lab-') as temporary:
        import os
        previous = os.environ.get('LAB_STATE_DIR')
        try:
            os.environ['LAB_STATE_DIR'] = str(Path(temporary) / 'config')
            config = load_config(Path(__file__).resolve().parents[2])
        finally:
            if previous is None:
                os.environ.pop('LAB_STATE_DIR', None)
            else:
                os.environ['LAB_STATE_DIR'] = previous
        for label, filename in [('Standard benchmark', 'conversations.json'),
                                ('Long-context stress benchmark', 'advanced_long_context.json')]:
            data = load_conversations(config.data_dir / filename)
            suite_config = replace(config, state_dir=Path(temporary) / Path(filename).stem, live_mode=False)
            rows = [run_agent_benchmark(name, cls(suite_config, force_offline=True), data, suite_config)
                    for name, cls in [('Baseline', BaselineAgent), ('Advanced', AdvancedAgent)]]
            print(label)
            print(f"Conversations: {len(data)}; training turns: {sum(len(c['turns']) for c in data)}; "
                  f"recall questions: {sum(len(c.get('recall_questions', [])) for c in data)}")
            print(format_rows(rows))
            print()


def run_bonus_experiments() -> None:
    """Synthetic before/after controls; no answer is passed into an agent."""
    with TemporaryDirectory(prefix='memory-bonus-') as temporary:
        import os
        previous = os.environ.get('LAB_STATE_DIR')
        try:
            os.environ['LAB_STATE_DIR'] = str(Path(temporary) / 'config')
            config = load_config(Path(__file__).resolve().parents[2])
        finally:
            if previous is None:
                os.environ.pop('LAB_STATE_DIR', None)
            else:
                os.environ['LAB_STATE_DIR'] = previous
        print('B1 confidence controls: heuristic scores, not calibrated probabilities')
        print('| Case | Threshold | Accepted fields | Fresh-thread location recall | Profile bytes |')
        print('| --- | --- | --- | --- | --- |')
        for label, threshold, declaration in [
            ('tentative / strict', 0.7, 'Có lẽ tôi sống ở Long An.'),
            ('tentative / permissive', 0.4, 'Có lẽ tôi sống ở Long An.'),
            ('direct / strict', 0.7, 'Tôi sống ở Long An.'),
        ]:
            cfg = replace(config, state_dir=Path(temporary) / label.replace(' / ', '-'),
                          live_mode=False, confidence_threshold=threshold)
            agent = AdvancedAgent(cfg, force_offline=True)
            learned = agent.reply('u', 'learn', declaration)
            answer = agent.reply('u', 'fresh', 'Nơi ở của tôi là gì?')['response']
            print(f"| {label} | {threshold} | {','.join(learned['accepted_profile_fields']) or 'none'}"
                  f" | {recall_points(answer, ['Long An']):.1f} | {agent.memory_file_size('u')} |")
        print()
        print('B2 decay controls: per-user turns; half-life=2; cutoff=.3; protected=name')
        print('| Case | Early location recall (turn 2) | Late location recall (turn 5) | Identity recall | Expired fields |')
        print('| --- | --- | --- | --- | --- |')
        for label, enabled, refresh in [('disabled', False, False),
                                        ('idle / enabled', True, False),
                                        ('reconfirmed / enabled', True, True)]:
            cfg = replace(config, state_dir=Path(temporary) / label.replace(' / ', '-'), live_mode=False)
            agent = AdvancedAgent(cfg, force_offline=True)
            if enabled:
                agent.configure_memory_decay(2, 0.3)
            agent.reply('u', 'learn', 'Tôi tên là Bảo Trâm. Tôi sống ở Long An.')
            early = agent.reply('u', 'early', 'Nơi ở của tôi là gì?')['response']
            agent.reply('u', 'idle', 'Xin chào')
            agent.reply('u', 'idle', 'Tôi vẫn sống ở Long An.' if refresh else 'Xin chào')
            late = agent.reply('u', 'late', 'Tên và nơi ở của tôi là gì?')
            print(f"| {label} | {recall_points(early, ['Long An']):.1f}"
                  f" | {recall_points(late['response'], ['Long An']):.1f}"
                  f" | {recall_points(late['response'], ['Bảo Trâm']):.1f}"
                  f" | {','.join(late['expired_profile_fields']) or 'none'} |")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Offline memory lab benchmarks')
    parser.add_argument('--bonus', action='store_true', help='Run confidence/decay controls')
    arguments = parser.parse_args()
    if arguments.bonus:
        run_bonus_experiments()
    else:
        main()
