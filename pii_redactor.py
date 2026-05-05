import re
import collections
import spacy

try:
    spacy.util.get_package_path('en_core_web_lg')
except Exception:
    raise ImportError('Missing required spacy model. Please run: setup.sh or python -m spacy download en_core_web_lg')

from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern

analyzer = AnalyzerEngine()

# Indian Aadhaar: 12 digits optionally grouped as XXXX-XXXX-XXXX
_AADHAAR_PATTERN = Pattern(name="aadhaar", regex=r"\b\d{4}[- ]?\d{4}[- ]?\d{4}\b", score=0.85)
analyzer.registry.add_recognizer(
    PatternRecognizer(supported_entity="IN_AADHAAR", patterns=[_AADHAAR_PATTERN])
)

# Entities to detect — excludes PERSON to avoid crop/place false positives
_ENTITIES = ["PHONE_NUMBER", "EMAIL_ADDRESS", "URL", "IN_AADHAAR"]

def redact_pii(text: str, language: str = "en", _counts: dict = None):
    """Redact PII in text. Pass a shared _counts dict per session for consistent placeholders."""
    if not text:
        return text, []

    if _counts is None:
        _counts = collections.defaultdict(int)

    audit_entries = []

    if language != "en":
        import re
        results = []
        for match in re.finditer(r'\b\d{10}\b', text):
            results.append(("PHONE_NUMBER", match.start(), match.end()))
        for match in re.finditer(r'\b\d{4}[- ]?\d{4}[- ]?\d{4}\b', text):
            results.append(("IN_AADHAAR", match.start(), match.end()))
        for match in re.finditer(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text):
            results.append(("EMAIL_ADDRESS", match.start(), match.end()))
        results = sorted(results, key=lambda x: x[1], reverse=True)
        
        redacted_text = text
        for r_type, start, end in results:
            entity_value = text[start:end]
            _counts[r_type] += 1
            placeholder = f"<{r_type}_{_counts[r_type]}>"
            audit_entries.append({"original_span": entity_value, "placeholder": placeholder, "entity_type": r_type})
            redacted_text = redacted_text[:start] + placeholder + redacted_text[end:]
        return redacted_text, audit_entries

    results = analyzer.analyze(text=text, entities=_ENTITIES, language="en")
    results = sorted(results, key=lambda x: x.start, reverse=True)
    redacted_text = text

    for r in results:
        entity_value = text[r.start:r.end]
        _counts[r.entity_type] += 1
        placeholder = f"<{r.entity_type}_{_counts[r.entity_type]}>"
        audit_entries.append({"original_span": entity_value, "placeholder": placeholder, "entity_type": r.entity_type})
        redacted_text = redacted_text[:r.start] + placeholder + redacted_text[r.end:]

    return redacted_text, audit_entries
