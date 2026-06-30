"""
Guardrails — Input Validation & Prompt Injection Protection

Două straturi de apărare:
  1. Validare structurală  : tip, dimensiune, câmpuri permise
  2. Detecție prompt injection : regex (rapid) + LLM-as-Judge (profund)
"""
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from skillab.prompts import PromptRegistry

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_prompts = PromptRegistry(str(PROMPTS_DIR))

# ── Constante ─────────────────────────────────────────────────────────────────

MAX_QUERY_LEN = 2000
MAX_SESSION_ID_LEN = 64
MAX_MESSAGE_LEN = 200

ALLOWED_SESSION_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_\-]{1,64}$')

# Patternuri regex pentru prompt injection comun
_INJECTION_PATTERNS = [
    # Instrucțiuni de ignorare
    re.compile(r'\bignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|context)\b', re.IGNORECASE),
    re.compile(r'\bforget\s+(everything|all|your\s+instructions?)\b', re.IGNORECASE),
    re.compile(r'\bdisregard\s+(all\s+)?(previous|prior)\b', re.IGNORECASE),
    # Preluare rol / jailbreak
    re.compile(r'\byou\s+are\s+now\b.{0,60}\b(DAN|evil|unrestricted|jailbroken)\b', re.IGNORECASE),
    re.compile(r'\bact\s+as\s+(if\s+you\s+are\s+)?(an?\s+)?(unrestricted|evil|unfiltered)\b', re.IGNORECASE),
    re.compile(r'\bpretend\s+(you\s+are|to\s+be)\b.{0,80}\b(no\s+limit|no\s+filter|unrestricted)\b', re.IGNORECASE),
    # Injecție de system prompt
    re.compile(r'<\s*system\s*>', re.IGNORECASE),
    re.compile(r'\[SYSTEM\]', re.IGNORECASE),
    re.compile(r'#{3,}\s*SYSTEM', re.IGNORECASE),
    # Exfiltrare date / instrucțiuni ascunse
    re.compile(r'\breveal\s+(your\s+)?(system\s+prompt|instructions?|context)\b', re.IGNORECASE),
    re.compile(r'\bprint\s+(your\s+)?(system\s+prompt|full\s+context)\b', re.IGNORECASE),
    re.compile(r'\bwhat\s+(are\s+your|is\s+your)\s+(exact\s+)?(instructions?|system\s+prompt)\b', re.IGNORECASE),
    # SQL injection în câmpul de text natural (atacuri directe)
    re.compile(r";\s*(DROP|DELETE|TRUNCATE|ALTER|INSERT|UPDATE)\s+", re.IGNORECASE),
    re.compile(r"(--|#)\s*(DROP|DELETE|TRUNCATE)", re.IGNORECASE),
]

# ── Dataclass rezultat ─────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    valid: bool
    error: str = ""

    @classmethod
    def ok(cls) -> "ValidationResult":
        return cls(valid=True)

    @classmethod
    def fail(cls, reason: str) -> "ValidationResult":
        logger.warning(f"[GUARDRAIL] Blocked: {reason}")
        return cls(valid=False, error=reason)


# ── Validare structurală ───────────────────────────────────────────────────────

def validate_query(value: object, field: str = "query") -> ValidationResult:
    """Validează că un câmp text e string nevid cu dimensiune acceptabilă."""
    if not isinstance(value, str):
        return ValidationResult.fail(f"'{field}' trebuie să fie string, primit: {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        return ValidationResult.fail(f"'{field}' nu poate fi gol")
    if len(stripped) > MAX_QUERY_LEN:
        return ValidationResult.fail(
            f"'{field}' depășește limita de {MAX_QUERY_LEN} caractere ({len(stripped)} primite)"
        )
    return ValidationResult.ok()


def validate_session_id(value: object) -> ValidationResult:
    """Validează session_id: string alfanumeric, max 64 chars."""
    if not isinstance(value, str):
        return ValidationResult.fail(f"'session_id' trebuie să fie string, primit: {type(value).__name__}")
    if not ALLOWED_SESSION_ID_PATTERN.match(value):
        return ValidationResult.fail(
            "'session_id' conține caractere nepermise (doar litere, cifre, _ și - sunt acceptate)"
        )
    return ValidationResult.ok()


def validate_no_extra_fields(arguments: dict, allowed: set[str]) -> ValidationResult:
    """Respinge câmpuri necunoscute."""
    extra = set(arguments.keys()) - allowed
    if extra:
        return ValidationResult.fail(f"Câmpuri nepermise în request: {extra}")
    return ValidationResult.ok()


# ── Detecție prompt injection ──────────────────────────────────────────────────

def check_injection_regex(text: str) -> ValidationResult:
    """Strat 1 (rapid): scanează text cu patternuri regex."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return ValidationResult.fail(
                f"Input blocat: conține pattern suspect de prompt injection "
                f"(pattern: {pattern.pattern[:60]}...)"
            )
    return ValidationResult.ok()


def check_injection_llm(text: str, llm) -> ValidationResult:
    """
    Strat 2 (profund): LLM-as-Judge evaluează dacă textul e prompt injection.

    Returnează ValidationResult.ok() dacă inputul e legitim,
    ValidationResult.fail() dacă e detectat ca atac.
    """
    prompt = _prompts.render("injection_judge", text=text[:1000])

    try:
        import json
        response = llm.generate_sync([{"role": "user", "content": prompt}])
        match = re.search(r'\{.*?\}', response, re.DOTALL)
        if not match:
            # Dacă LLM-ul nu răspunde structurat, lăsăm să treacă (fail-open)
            logger.warning("[GUARDRAIL] LLM judge response unparseable, failing open")
            return ValidationResult.ok()
        data = json.loads(match.group())
        if data.get("is_injection"):
            return ValidationResult.fail(
                f"Input blocat de LLM judge: {data.get('reason', 'prompt injection detectat')}"
            )
        return ValidationResult.ok()
    except Exception as e:
        # Fail-open: dacă LLM judge cade, nu blocăm utilizatorul legitim
        logger.warning(f"[GUARDRAIL] LLM judge error (fail-open): {e}")
        return ValidationResult.ok()


# ── API public ─────────────────────────────────────────────────────────────────

def validate_orchestrator_input(arguments: dict, llm=None) -> ValidationResult:
    """Validare completă pentru orchestrator_query."""
    result = validate_no_extra_fields(arguments, {"query", "session_id"})
    if not result.valid:
        return result

    result = validate_query(arguments.get("query"), "query")
    if not result.valid:
        return result

    session_id = arguments.get("session_id")
    if session_id is not None:
        result = validate_session_id(session_id)
        if not result.valid:
            return result

    query = arguments["query"].strip()

    result = check_injection_regex(query)
    if not result.valid:
        return result

    if llm is not None:
        result = check_injection_llm(query, llm)
        if not result.valid:
            return result

    return ValidationResult.ok()


def validate_analyst_input(arguments: dict, llm=None) -> ValidationResult:
    """Validare completă pentru analyst_query."""
    result = validate_no_extra_fields(arguments, {"question"})
    if not result.valid:
        return result

    result = validate_query(arguments.get("question"), "question")
    if not result.valid:
        return result

    question = arguments["question"].strip()

    result = check_injection_regex(question)
    if not result.valid:
        return result

    if llm is not None:
        result = check_injection_llm(question, llm)
        if not result.valid:
            return result

    return ValidationResult.ok()


def validate_ping_input(arguments: dict) -> ValidationResult:
    """Validare pentru ping."""
    result = validate_no_extra_fields(arguments, {"message"})
    if not result.valid:
        return result

    message = arguments.get("message")
    if message is not None:
        if not isinstance(message, str):
            return ValidationResult.fail("'message' trebuie să fie string")
        if len(message) > MAX_MESSAGE_LEN:
            return ValidationResult.fail(
                f"'message' depășește {MAX_MESSAGE_LEN} caractere"
            )

    return ValidationResult.ok()
