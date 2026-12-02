from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (CompactMemoryManager, UserProfileStore, estimate_tokens,
                          extract_profile_updates)


def make_config(tmp_path: Path):
    return replace(load_config(tmp_path), state_dir=tmp_path / 'isolated-state', live_mode=False,
                   compact_threshold_tokens=100, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / 'profiles')
    assert store.read_text('Case') == ''
    store.write_text('Case', 'Bắc Giang và Bắc Giang')
    store.write_text('case', 'Phú Yên')
    assert store.path_for('Case') != store.path_for('case')
    assert store.edit_text('Case', 'Bắc Giang', 'Long An')
    assert not store.edit_text('Case', 'không tồn tại', 'x')
    restarted = UserProfileStore(tmp_path / 'profiles')
    assert restarted.read_text('Case') == 'Long An và Bắc Giang'
    assert restarted.read_text('case') == 'Phú Yên'
    assert store.file_size('Case') == len('Long An và Bắc Giang'.encode('utf-8'))
    for unsafe in ('../escape', '..\\escape', 'C:/escape'):
        with pytest.raises(ValueError):
            store.write_text(unsafe, 'x')


def test_compact_trigger(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(cfg.compact_threshold_tokens, cfg.compact_keep_messages)
    first = 'Tôi tên là Bảo Trâm.'
    manager.append('long', 'user', first)
    for i in range(16):
        manager.append('long', 'user', ('Thảo luận hệ thống phân tán. ' * 30) + str(i))
    recent = [{'role': 'user', 'content': 'Gần nhất A'}, {'role': 'assistant', 'content': 'Gần nhất B'}]
    for item in recent:
        manager.append('long', **item)
    ctx = manager.context('long')
    assert ctx['messages'] == recent
    assert 'Bảo Trâm' in ctx['summary']
    assert ctx['compactions'] >= 2
    assert estimate_tokens(ctx['summary']) < estimate_tokens('Thảo luận hệ thống phân tán. ' * 480)
    assert manager.compaction_count('untouched') == 0
    ctx['messages'].clear()
    assert manager.context('long')['messages'] == recent


def test_cross_session_recall(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    base, advanced = BaselineAgent(cfg, True), AdvancedAgent(cfg, True)
    declaration = 'Tôi tên là Bảo Trâm. Tôi sống ở Long An. Tôi làm kỹ sư dữ liệu.'
    for agent in (base, advanced):
        agent.reply('student', 'learn', declaration)
        assert 'Bảo Trâm' in agent.reply('student', 'learn', 'Tên tôi là gì?')['response']
    assert 'Bảo Trâm' not in base.reply('student', 'fresh', 'Tên tôi là gì?')['response']
    restarted = AdvancedAgent(cfg, True)
    answer = restarted.reply('student', 'fresh', 'Tên và nơi ở của tôi là gì?')['response']
    assert 'Bảo Trâm' in answer and 'Long An' in answer
    restarted.reply('student', 'fresh', 'Tôi không còn ở Long An, giờ tôi sống ở Phú Yên.')
    restarted.reply('student', 'fresh', 'Hà Nội chỉ là nơi đi họp, tôi không sống ở đó.')
    old_profile = restarted.profile_store.read_text('student')
    restarted.reply('student', 'question', 'Tôi có sống ở Long An không?')
    assert restarted.profile_store.read_text('student') == old_profile
    answer = restarted.reply('student', 'recall', 'Nơi ở và nghề của tôi là gì?')['response']
    assert 'Phú Yên' in answer and 'Long An' not in answer and 'kỹ sư dữ liệu' in answer
    assert 'Bảo Trâm' not in restarted.reply('stranger', 'other', 'Tên tôi là gì?')['response']


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    base, advanced = BaselineAgent(cfg, True), AdvancedAgent(cfg, True)
    totals = [0, 0]
    for i in range(24):
        message = ('Bối cảnh dài về xử lý giao dịch và hàng đợi. ' * 15) + str(i)
        for index, agent in enumerate((base, advanced)):
            result = agent.reply('reader', 'long', message)
            totals[index] += estimate_tokens(message) + estimate_tokens(result['response'])
            assert agent.token_usage('long') == totals[index]
    assert advanced.compaction_count('long') > 1
    assert 0 < advanced.prompt_token_usage('long') < base.prompt_token_usage('long')
    assert base.compaction_count('long') == base.memory_file_size('reader') == 0


def test_question_noise_and_unicode():
    assert extract_profile_updates('Tôi đang sống ở Long An phải không?') == {}
    message = unicodedata.normalize('NFD', 'Tôi sống ở Phú Yên.')
    assert extract_profile_updates(message)['location'] == 'Phú Yên'
    assert extract_profile_updates('Hà Nội chỉ là nơi đi họp, mình không sống ở đó.') == {}


@pytest.mark.parametrize('agent_type', [BaselineAgent, AdvancedAgent])
def test_thread_ownership_is_enforced(tmp_path, agent_type):
    agent = agent_type(make_config(tmp_path), True)
    agent.reply('one', 'shared', 'Tôi tên là Bảo Trâm.')
    with pytest.raises(ValueError):
        agent.reply('two', 'shared', 'Tên tôi là gì?')


def test_prompt_components_counted_once(tmp_path):
    agent = AdvancedAgent(replace(make_config(tmp_path), compact_threshold_tokens=10000), True)
    message = 'Tôi tên là Khánh Vy.'
    reply = agent.reply('one', 'a', message)
    assert reply['prompt_tokens'] == estimate_tokens(agent.profile_store.read_text('one')) + estimate_tokens(message)
    previous = agent.prompt_token_usage('a')
    message = 'Tên tôi là gì?'
    result = agent.reply('one', 'a', message)
    expected = (estimate_tokens(agent.profile_store.read_text('one'))
                + estimate_tokens('Tôi tên là Khánh Vy.')
                + estimate_tokens(reply['response']) + estimate_tokens(message))
    assert result['prompt_tokens'] == expected
    assert agent.prompt_token_usage('a') == previous + expected


@pytest.mark.parametrize('noise', [
    'Mình đang nói về việc mở rộng hạ tầng.',
    'Bạn nhớ giúp mình là thông tin nơi ở đã thay đổi.',
    'Mình kết thúc chuỗi dài ở đây.',
    'Hôm nay mình làm việc ở quán cà phê gần bến tàu.',
    'Mình vẫn làm việc từ xa với team cũ.',
])
def test_transient_text_does_not_replace_location_or_profession(tmp_path, noise):
    agent = AdvancedAgent(make_config(tmp_path), True)
    agent.reply('u', 'one', 'Mình sống ở Bắc Giang. Mình làm giáo viên.')
    agent.reply('u', 'one', noise)
    facts = agent.profile_store.facts('u')
    assert facts['location'] == 'Bắc Giang'
    assert facts['profession'] == 'giáo viên'


def test_location_correction_keeps_profession_and_summary_facts(tmp_path):
    agent = AdvancedAgent(make_config(tmp_path), True)
    agent.reply('u', 'one', 'Mình sống ở Long An. Mình làm giáo viên.')
    agent.reply('u', 'one', 'Mình không còn ở Long An, giờ mình chuyển sang sống ở Phú Yên.')
    answer = agent.reply('u', 'recall', 'Nơi ở và nghề hiện tại là gì?')['response']
    assert 'Phú Yên' in answer and 'giáo viên' in answer and 'Long An' not in answer
    for index in range(12):
        agent.reply('u', 'one', 'Thảo luận giao thức và hàng đợi. ' * 40 + str(index))
    answer = agent.reply('u', 'one', 'Nơi ở và nghề hiện tại là gì?')['response']
    assert 'Phú Yên' in answer and 'giáo viên' in answer and 'Long An' not in answer
