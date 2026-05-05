from schemas import LogSession, TrainingMetadata

def validate_trajectory(session: LogSession) -> bool:
    """Basic validation for agent trajectories."""
    if not session.agent_turns:
        return True # Can be just Q&A
        
    tool_calls_seen = set()
    
    for turn in session.agent_turns:
        for part in turn.parts:
            if part.part_kind == "tool-call":
                if not part.tool_name:
                    return False
                if part.tool_call_id:
                    tool_calls_seen.add(part.tool_call_id)
            elif part.part_kind == "tool-return":
                if not part.content:
                    return False
                # Tool return must occur after tool call
                if part.tool_call_id and part.tool_call_id not in tool_calls_seen:
                    return False

    return True

def tag_complexity(session: LogSession, max_tokens: int = 8192) -> TrainingMetadata:
    """Tag trajectory complexity."""
    num_tools = 0
    unique_tools = set()
    has_recovery = False
    total_tokens = 0
    
    for turn in session.agent_turns:
        if turn.usage:
            total_tokens += turn.usage.get("input_tokens", 0) + turn.usage.get("output_tokens", 0)
            
        for p in turn.parts:
            if p.part_kind == "tool-call":
                num_tools += 1
                if p.tool_name:
                    unique_tools.add(p.tool_name)
            if p.part_kind == "tool-return" and p.content:
                content_lower = str(p.content).lower()
                if any(err in content_lower for err in ["error", "timeout", "failed", "no results"]):
                    has_recovery = True

    if num_tools == 0:
        complexity = "simple"
    elif (num_tools == 1 or num_tools == 2) and not has_recovery:
        complexity = "moderate"
    else:
        complexity = "complex"

    student_eligible = not (num_tools > 4 or total_tokens > max_tokens)

    return TrainingMetadata(
        tool_count=num_tools,
        unique_tools=list(unique_tools),
        has_recovery=has_recovery,
        complexity_tier=complexity,
        is_agentic=num_tools > 0,
        total_tokens=total_tokens,
        student_eligible=student_eligible
    )
