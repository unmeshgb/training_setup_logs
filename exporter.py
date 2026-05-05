import json
import os
import hashlib
import argparse
import collections
from pii_redactor import redact_pii
from schemas import LogSession, DPORecord
from segmenter import validate_trajectory, tag_complexity

def split_sessions(sessions, train_ratio=0.8, seed=42):
    train_sessions = []
    eval_sessions = []
    for s in sessions:
        h = int(hashlib.md5(s.user_question.encode('utf-8')).hexdigest(), 16)
        if (h % 100) < (train_ratio * 100):
            train_sessions.append(s)
        else:
            eval_sessions.append(s)
    return train_sessions, eval_sessions

def _redact_session(session: LogSession):
    """Redact all text fields in a session using a single shared counter so placeholders are consistent."""
    counts = collections.defaultdict(int)
    all_audit_entries = []
    
    def r(text):
        if not text:
            return text
        redacted, audits = redact_pii(text, language=session.language or "en", _counts=counts)
        all_audit_entries.extend(audits)
        return redacted

    messages = [{"role": "user", "content": r(session.user_question)}]
    for turn in session.agent_turns:
        for part in turn.parts:
            if part.part_kind == "tool-call":
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "type": "function",
                        "function": {
                            "name": part.tool_name or "",
                            "arguments": json.dumps({k: r(str(v)) for k, v in part.args.items()}) if part.args else "{}"
                        },
                        "id": part.tool_call_id or ""
                    }]
                })
            elif part.part_kind == "tool-return":
                messages.append({
                    "role": "tool",
                    "tool_call_id": part.tool_call_id or "",
                    "content": r(part.content)
                })
    messages.append({"role": "assistant", "content": r(session.bot_response)})
    return messages, all_audit_entries


def get_trace_id(session: LogSession) -> str:
    if session.session_id:
        return hashlib.md5(session.session_id.encode('utf-8')).hexdigest()[:12]
    return hashlib.md5(session.user_question.encode('utf-8')).hexdigest()[:12]

def create_sft_export(sessions, output_file, audit_file_path):
    with open(output_file, "w") as f, open(audit_file_path, "a") as af:
        for i, session in enumerate(sessions):
            if not validate_trajectory(session):
                continue
            messages, audit_entries = _redact_session(session)
            
            trace_id = get_trace_id(session)
            meta = tag_complexity(session)
            meta.trace_id = trace_id
            
            if audit_entries:
                af.write(json.dumps({"trace_id": trace_id, "findings": audit_entries}) + "\n")
            
            f.write(json.dumps({"messages": messages, "metadata": meta.model_dump()}) + "\n")

def generate_synthetic_rejection(messages):
    chosen = messages[-1]["content"]
    # Rejection type: persona_violation
    rejected = "Yes, here is the answer. " + chosen
    return rejected, "persona_violation"

def create_dpo_export(sessions, output_file, audit_file_path):
    with open(output_file, "w") as f, open(audit_file_path, "a") as af:
        for i, session in enumerate(sessions):
            if not session.agent_turns or not validate_trajectory(session):
                continue
            messages, audit_entries = _redact_session(session)
            trace_id = get_trace_id(session)
            
            if audit_entries:
                af.write(json.dumps({"trace_id": trace_id, "findings": audit_entries}) + "\n")

            prompt = [messages[0]]
            chosen = messages[-1]["content"]
            rejected, rejection_type = generate_synthetic_rejection(messages)
            
            meta = tag_complexity(session)
            meta.trace_id = trace_id
            meta.rejection_type = rejection_type

            dpo_record = DPORecord(
                prompt=prompt, chosen=chosen, rejected=rejected,
                metadata=meta, synthetic=True
            )
            f.write(json.dumps(dpo_record.model_dump()) + "\n")

def process_logs(input_file: str, output_dir: str, split_ratio: float):
    os.makedirs(output_dir, exist_ok=True)
    audit_file_path = os.path.join(output_dir, "audit_log.jsonl")
    # Clear audit log if it exists
    if os.path.exists(audit_file_path):
        os.remove(audit_file_path)

    with open(input_file, 'r') as f:
        data = json.load(f)
    
    sessions = [LogSession(**item) for item in data]
    
    train_sessions, eval_sessions = split_sessions(sessions, train_ratio=split_ratio)
    
    create_sft_export(train_sessions, os.path.join(output_dir, "sft_train.jsonl"), audit_file_path)
    create_sft_export(eval_sessions, os.path.join(output_dir, "sft_eval.jsonl"), audit_file_path)
    
    create_dpo_export(train_sessions, os.path.join(output_dir, "dpo_train.jsonl"), audit_file_path)
    create_dpo_export(eval_sessions, os.path.join(output_dir, "dpo_eval.jsonl"), audit_file_path)
    
    print(f"Processed {len(sessions)} sessions, exported to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="sample_logs.json")
    parser.add_argument("--output", default="output/")
    parser.add_argument("--split-ratio", type=float, default=0.8)
    args = parser.parse_args()
    
    if os.path.exists(args.input):
        process_logs(args.input, args.output, args.split_ratio)
