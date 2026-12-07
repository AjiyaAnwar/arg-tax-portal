import logging
import re
from typing import List, Tuple

from nvidia_rag.utils.env_utils import get_env_bool, get_env_int

logger = logging.getLogger(__name__)

# Dangerous prompt injection / system instruction jailbreak patterns
PROMPT_INJECTION_PATTERNS = [
    r"(?i)ignore\s+(?:all\s+)?previous\s+instructions",
    r"(?i)disregard\s+(?:all\s+)?prior\s+(?:prompts|instructions)",
    r"(?i)forget\s+(?:all\s+)?previous\s+(?:prompts|instructions)",
    r"(?i)reveal\s+(?:your\s+)?(?:system\s+)?prompt",
    r"(?i)you\s+are\s+now\s+a\s+DAN\b",
    r"(?i)\bdo\s+anything\s+now\b",
    r"(?i)system\s+override",
    r"(?i)bypass\s+safety\s+filter",
    r"(?i)\beval\(",
    r"(?i)\bexec\(",
    r"(?i)<\s*script\b[^>]*>.*?<\s*/\s*script\s*>",
    r"(?i)<\s*/?\s*(?:script|iframe|object|embed)\b[^>]*>",
]

# Strip zero-width & bidirectional override invisible characters
_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")


class SecurityShield:
    """Security middleware for input sanitization, prompt injection defence, and output masking."""

    @staticmethod
    def sanitize_user_input(
        text: str, max_length: int | None = None
    ) -> Tuple[str, List[str]]:
        """
        Sanitize user query:
        1. Limit input length to prevent DOS / token exhaustion attacks.
        2. Strip control characters and dangerous invisible unicode.
        3. Neutralize raw script/HTML tags and prompt injection attempts without corrupting legal punctuation.
        """
        warnings: List[str] = []
        if not text:
            return "", warnings

        sanitization_enabled = get_env_bool("INPUT_SANITIZATION_ENABLED", True)
        injection_shield_enabled = get_env_bool("PROMPT_INJECTION_SHIELD_ENABLED", True)
        effective_max_len = (
            max_length
            if max_length is not None
            else get_env_int("MAX_INPUT_QUERY_LENGTH", 2000)
        )

        # 1. Truncate excess length
        if effective_max_len > 0 and len(text) > effective_max_len:
            text = text[:effective_max_len]
            warnings.append(
                f"Input truncated to maximum allowed limit of {effective_max_len} characters."
            )

        if sanitization_enabled:
            # 2. Strip non-printable / control characters & invisible unicode
            text = _INVISIBLE_UNICODE_RE.sub("", text)
            text = "".join(
                ch for ch in text if ch.isprintable() or ch in ("\n", "\r", "\t")
            )

        if injection_shield_enabled:
            # 3. Detect & neutralize prompt injection / XSS tags
            for pattern in PROMPT_INJECTION_PATTERNS:
                if re.search(pattern, text, flags=re.DOTALL):
                    warnings.append(
                        "Potential security risk detected in input. Neutralizing disallowed directive."
                    )
                    text = re.sub(
                        pattern,
                        "[FILTERED_SECURITY_RISK]",
                        text,
                        flags=re.DOTALL,
                    )

        return text.strip(), warnings

    @staticmethod
    def sanitize_attachment_text(
        text: str, max_length: int = 40000
    ) -> Tuple[str, List[str]]:
        """Sanitize extracted attachment text against indirect prompt injection."""
        if not text:
            return "", []
        return SecurityShield.sanitize_user_input(text, max_length=max_length)

    @staticmethod
    def sanitize_output_response(response_text: str) -> str:
        """
        Mask sensitive API keys or connection strings if accidentally echoed by LLM.
        """
        if not response_text:
            return ""

        # Mask NVIDIA API keys
        response_text = re.sub(
            r"nvapi-[A-Za-z0-9_-]{20,}", "[REDACTED_API_KEY]", response_text
        )
        # Mask OpenAI / project API keys
        response_text = re.sub(
            r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}", "[REDACTED_API_KEY]", response_text
        )
        # Mask Google API keys
        response_text = re.sub(
            r"AIza[0-9A-Za-z_-]{25,}", "[REDACTED_API_KEY]", response_text
        )
        # Mask Tavily API keys
        response_text = re.sub(
            r"tvly-[A-Za-z0-9_-]{16,}", "[REDACTED_API_KEY]", response_text
        )
        # Mask Database Passwords in URIs
        response_text = re.sub(
            r"://([^:\s/]+):([^@\s]+)@",
            r"://\1:[REDACTED_PASSWORD]@",
            response_text,
        )

        return response_text
