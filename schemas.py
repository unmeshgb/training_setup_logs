from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Part(BaseModel):
    part_kind: str
    tool_name: Optional[str] = None
    args: Optional[Dict[str, Any]] = None
    content: Optional[str] = None
    tool_call_id: Optional[str] = None

class AgentTurn(BaseModel):
    parts: List[Part]
    timestamp: str
    tool_call_id: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    model_name: Optional[str] = None
    finish_reason: Optional[str] = None
    run_id: Optional[str] = None
    provider_name: Optional[str] = None

class LogSession(BaseModel):
    session_id: Optional[str] = None
    language: Optional[str] = None
    domain: Optional[str] = None
    user_question: str
    bot_response: str
    agent_turns: List[AgentTurn] = Field(default_factory=list)

class TrainingMetadata(BaseModel):
    tool_count: int
    unique_tools: List[str]
    has_recovery: bool
    complexity_tier: str
    is_agentic: bool
    total_tokens: int = 0
    student_eligible: bool = True
    trace_id: Optional[str] = None
    rejection_type: Optional[str] = None

class DPORecord(BaseModel):
    prompt: List[Dict[str, Any]]
    chosen: str
    rejected: str
    metadata: TrainingMetadata
    synthetic: Optional[bool] = None
