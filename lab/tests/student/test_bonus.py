"""Offline bonus evidence: confidence gating and deterministic frequency decay."""
from dataclasses import replace
import json

import pytest

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import MemoryDecayPolicy, extract_profile_candidates, extract_profile_updates


def agent_at(path, threshold=0.7):
    config = replace(load_config(path), state_dir=path / 'state', live_mode=False,
                     confidence_threshold=threshold, compact_threshold_tokens=80,
                     compact_keep_messages=2)
    return AdvancedAgent(config, force_offline=True)


def test_confidence_threshold_changes_persistent_recall(tmp_path):
    cautious = agent_at(tmp_path / 'cautious', 0.7)
    permissive = agent_at(tmp_path / 'permissive', 0.4)
    message = 'Có lẽ tôi sống ở Phú Yên.'
    rejected = cautious.reply('u', 'learn', message)
    accepted = permissive.reply('u', 'learn', message)
    assert rejected['rejected_profile_fields'] == ['location']
    assert accepted['accepted_profile_fields'] == ['location']
    before = cautious.reply('u', 'fresh', 'Nơi ở của tôi là gì?')['response']
    after = permissive.reply('u', 'fresh', 'Nơi ở của tôi là gì?')['response']
    assert 'Phú Yên' not in before and 'Phú Yên' in after
    assert cautious.memory_file_size('u') == 0 < permissive.memory_file_size('u')
    print('B1 tentative=.45: threshold=.7 rejects; threshold=.4 persists and recalls.')
    cautious.reply('u', 'confirm', 'Tôi sống ở Phú Yên.')
    restarted = agent_at(tmp_path / 'cautious', 0.7)
    assert 'Phú Yên' in restarted.reply('u', 'restart', 'Nơi ở của tôi là gì?')['response']
    print('B1 direct=.95: threshold=.7 accepts; recall survives restart.')


def test_confidence_is_local_and_low_correction_cannot_overwrite(tmp_path):
    candidates = extract_profile_candidates('Tôi tên là Bảo Trâm. Hình như tôi sống ở Long An.')
    assert candidates['name'].confidence == 0.95
    assert candidates['location'].confidence == 0.45
    assert extract_profile_updates('Hình như tôi sống ở Long An.') == {}
    agent = agent_at(tmp_path)
    agent.reply('u', 'one', 'Tôi sống ở Bắc Giang.')
    agent.reply('u', 'one', 'Có lẽ tôi sống ở Phú Yên.')
    answer = agent.reply('u', 'one', 'Nơi ở của tôi là gì?')['response']
    assert 'Bắc Giang' in answer and 'Phú Yên' not in answer
    agent.reply('u', 'one', 'Tôi không còn ở Bắc Giang, giờ tôi sống ở Phú Yên.')
    answer = agent.reply('u', 'fresh', 'Nơi ở của tôi là gì?')['response']
    assert 'Phú Yên' in answer and 'Bắc Giang' not in answer


def test_tentative_claim_cannot_erase_clear_fact_in_same_message(tmp_path):
    agent = agent_at(tmp_path)
    agent.reply('u', 'one', 'Tôi sống ở Bắc Giang. Có lẽ tôi sống ở Phú Yên.')
    answer = agent.reply('u', 'fresh', 'Nơi ở của tôi là gì?')['response']
    assert 'Bắc Giang' in answer and 'Phú Yên' not in answer


@pytest.mark.parametrize('threshold,learned', [(0.95, True), (0.95001, False)])
def test_confidence_boundary_and_no_summary_bypass(tmp_path, threshold, learned):
    agent = agent_at(tmp_path, threshold)
    agent.reply('u', 'one', 'Tôi sống ở Long An.')
    for index in range(6):
        agent.reply('u', 'one', 'Bối cảnh dài về giao thức. ' * 30 + str(index))
    assert agent.compaction_count('one') > 0
    answer = agent.reply('u', 'one', 'Nơi ở của tôi là gì?')['response']
    assert ('Long An' in answer) is learned


@pytest.mark.parametrize('threshold', [-0.1, 1.1, float('nan'), float('inf')])
def test_invalid_confidence_threshold(tmp_path, threshold):
    with pytest.raises(ValueError):
        agent_at(tmp_path, threshold)


def test_decay_formula_expiry_and_protected_identity(tmp_path):
    policy = MemoryDecayPolicy(half_life_turns=2, min_strength=0.3)
    assert policy.strength(0.95, 2) == pytest.approx(0.475)
    assert policy.strength(0.95, 4) == pytest.approx(0.2375)
    agent = agent_at(tmp_path)
    agent.configure_memory_decay(2, 0.3)
    agent.reply('u', 'one', 'Tôi tên là Bảo Trâm. Tôi sống ở Long An.')  # tick 1
    before = agent.reply('u', 'early', 'Nơi ở của tôi là gì?')['response']  # tick 2
    assert 'Long An' in before
    for i in range(2):  # ticks 3 and 4; questions must not count as confirmation
        assert 'Long An' in agent.reply('u', f'question-{i}', 'Nơi ở của tôi là gì?')['response']
    expiry = agent.reply('u', 'expired', 'Tên và nơi ở của tôi là gì?')  # tick 5
    assert expiry['expired_profile_fields'] == ['location']
    assert 'Long An' not in expiry['response'] and 'Bảo Trâm' in expiry['response']
    assert 'Long An' not in agent.profile_store.read_text('u')
    print('B2 half-life=2, cutoff=.3: location present at turn 2, expired at turn 5; name protected.')


def test_decay_refresh_and_policy_survive_restart(tmp_path):
    refreshed = agent_at(tmp_path / 'refreshed')
    idle = agent_at(tmp_path / 'idle')
    for agent in (refreshed, idle):
        agent.configure_memory_decay(2, 0.3)
        agent.reply('u', 'one', 'Tôi sống ở Long An.')
        agent.reply('u', 'one', 'Xin chào')
        agent.reply('u', 'one', 'Chào bạn')
    refreshed.reply('u', 'one', 'Tôi vẫn sống ở Long An.')  # tick 4 reconfirmation
    idle.reply('u', 'one', 'Xin chào')
    restarted = agent_at(tmp_path / 'refreshed')
    assert 'Long An' in restarted.reply('u', 'fresh', 'Nơi ở của tôi là gì?')['response']
    assert 'Long An' not in idle.reply('u', 'fresh', 'Nơi ở của tôi là gì?')['response']
    for index in range(3):  # ticks 6, 7, 8; confirmation was turn 4
        result = restarted.reply('u', f'idle-{index}', 'Xin chào')
    assert result['expired_profile_fields'] == ['location']
    print('B2 same elapsed turns: reconfirmed fact survives, idle fact expires; persisted policy continues after restart.')


def test_decay_is_opt_in_and_user_clocks_are_independent(tmp_path):
    ordinary = agent_at(tmp_path / 'ordinary')
    decay = agent_at(tmp_path / 'decay')
    decay.configure_memory_decay(2)
    for user in ('a', 'b'):
        for agent in (ordinary, decay):
            agent.reply(user, f'learn-{user}', 'Tôi sống ở Long An.')
    for index in range(10):
        ordinary.reply('a', 'learn-a', 'Xin chào')
        decay.reply('a', 'learn-a', 'Xin chào')
    assert 'Long An' in ordinary.reply('a', 'recall', 'Nơi ở là gì?')['response']
    assert '- memory:' not in ordinary.profile_store.read_text('a')
    assert 'Long An' not in decay.reply('a', 'recall-a', 'Nơi ở là gì?')['response']
    assert 'Long An' in decay.reply('b', 'recall-b', 'Nơi ở là gì?')['response']
    print('B2 default disabled keeps fact; activity of user a does not age user b.')


def test_expired_fact_not_resurrected_from_recent_or_summary(tmp_path):
    agent = agent_at(tmp_path)
    agent.configure_memory_decay(1, 0.5)
    agent.reply('u', 'one', 'Tôi sống ở Long An.')
    result = agent.reply('u', 'one', 'Nơi ở của tôi là gì?')  # .95 / 2 < .5
    assert result['expired_profile_fields'] == ['location']
    assert 'Long An' not in result['response']
    for index in range(4):
        agent.reply('u', 'one', 'Bối cảnh dài về giao thức. ' * 30 + str(index))
    assert agent.compaction_count('one') > 0
    assert 'Long An' not in agent.reply('u', 'one', 'Nơi ở của tôi là gì?')['response']
    # Reconfirming after expiry is a new assertion, so it can restore the fact.
    result = agent.reply('u', 'one', 'Tôi sống ở Long An.')
    assert result['accepted_profile_fields'] == ['location']
    assert agent.profile_store.facts('u')['location'] == 'Long An'


def test_disabling_decay_pauses_clock(tmp_path):
    agent = agent_at(tmp_path)
    agent.configure_memory_decay(2)
    agent.reply('u', 'one', 'Tôi sống ở Long An.')
    agent.configure_memory_decay(None)
    for index in range(12):
        agent.reply('u', 'one', 'Xin chào')
    assert 'Long An' in agent.reply('u', 'fresh', 'Nơi ở là gì?')['response']
    metadata = next(line[len('- memory:'):] for line in agent.profile_store.read_text('u').splitlines()
                    if line.startswith('- memory:'))
    assert json.loads(metadata)['tick'] == 1


@pytest.mark.parametrize('options', [
    {'half_life_turns': 0}, {'half_life_turns': -1}, {'half_life_turns': True},
    {'half_life_turns': 1.5}, {'min_strength': 0}, {'min_strength': float('nan')},
    {'protected_fields': ('unknown',)},
])
def test_decay_policy_validation(options):
    with pytest.raises(ValueError):
        MemoryDecayPolicy(**options)
