import pytest
import json
import tempfile
import os
from pii_redactor import redact_pii
from segmenter import tag_complexity, validate_trajectory
from schemas import LogSession
from exporter import create_sft_export, create_dpo_export

@pytest.fixture
def mock_session():
    return LogSession(
        user_question='My email is test@example.com',
        bot_response='Thanks for contacting us.',
        agent_turns=[
            {'timestamp': '1', 'parts': [{'part_kind': 'tool-call', 'tool_name': 't1', 'tool_call_id': 'c1'}]},
            {'timestamp': '2', 'parts': [{'part_kind': 'tool-return', 'tool_name': 't1', 'tool_call_id': 'c1', 'content': 'result1'}]},
            {'timestamp': '3', 'parts': [{'part_kind': 'tool-call', 'tool_name': 't2', 'tool_call_id': 'c2'}]},
            {'timestamp': '4', 'parts': [{'part_kind': 'tool-return', 'tool_name': 't2', 'tool_call_id': 'c2', 'content': 'error: timeout'}]},
            {'timestamp': '5', 'parts': [{'part_kind': 'tool-call', 'tool_name': 't3', 'tool_call_id': 'c3'}]},
            {'timestamp': '6', 'parts': [{'part_kind': 'tool-return', 'tool_name': 't3', 'tool_call_id': 'c3', 'content': 'result3'}]},
        ]
    )

def test_redact_pii():
    text = 'Call 9876543210 or email test@example.com'
    redacted, _ = redact_pii(text)
    assert '9876543210' not in redacted
    assert 'test@example.com' not in redacted
    assert '<PHONE_NUMBER_1>' in redacted
    assert '<EMAIL_ADDRESS_1>' in redacted

def test_tag_complexity(mock_session):
    meta = tag_complexity(mock_session)
    assert meta.complexity_tier == 'complex'

def test_validate_trajectory():
    session = LogSession(
        user_question='x', bot_response='y',
        agent_turns=[{'timestamp':'1', 'parts': [{'part_kind': 'tool-call'}]}]
    )
    assert not validate_trajectory(session)

def test_sft_export_format(mock_session):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as tmp:
        tmp_name = tmp.name
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as tmp_audit:
        tmp_audit_name = tmp_audit.name
    create_sft_export([mock_session], tmp_name, tmp_audit_name)
    with open(tmp_name) as f:
        data = json.loads(f.read().strip())
    assert 'messages' in data
    assert len(data['messages']) > 0
    os.unlink(tmp_name)
    os.unlink(tmp_audit_name)

def test_dpo_export_format(mock_session):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as tmp:
        tmp_name = tmp.name
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as tmp_audit:
        tmp_audit_name = tmp_audit.name
    create_dpo_export([mock_session], tmp_name, tmp_audit_name)
    with open(tmp_name) as f:
        data = json.loads(f.read().strip())
    assert 'prompt' in data
    assert 'chosen' in data
    assert 'rejected' in data
    os.unlink(tmp_name)
    os.unlink(tmp_audit_name)