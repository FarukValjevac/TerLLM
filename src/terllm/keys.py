import os
import re
from contextlib import suppress

import keyring
from keyring.errors import KeyringError, NoKeyringError, PasswordDeleteError

SERVICE = "terllm"
ENV_VARS = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
PRIVACY_WARNINGS = {
    "gemini": "Warning: Gemini's free tier may use your prompts, including your source code, to train its models.",
}
REDACTED = "[REDACTED]"
_SECRET_PATTERNS = (
    re.compile(r"(authorization[\"']?\s*[:=]\s*[\"']?bearer\s+)[^\s\"',;}]+", re.IGNORECASE),
    re.compile(r"([?&](?:api_)?key=)[^&\s\"'#]+", re.IGNORECASE),
)


class KeysError(Exception):
    """A key problem the user can fix; the message never contains a key."""


def check_provider(provider: str) -> None:
    if provider not in ENV_VARS:
        raise KeysError(f"Unknown provider '{provider}'. Known providers: {', '.join(ENV_VARS)}.")


def read_key(provider: str) -> str:
    check_provider(provider)
    try:
        key = keyring.get_password(SERVICE, provider)
    except NoKeyringError:
        key = None
    key = key or os.environ.get(ENV_VARS[provider])
    if not key:
        raise KeysError(
            f"No {provider} key: it is not in the OS keychain and {ENV_VARS[provider]} is not set. "
            f"Run `terllm key set {provider}` or set {ENV_VARS[provider]}."
        )
    return key


def store_key(provider: str, key: str) -> None:
    check_provider(provider)
    try:
        keyring.set_password(SERVICE, provider, key)
    except KeyringError:
        raise _keychain_unusable(provider) from None


def delete_key(provider: str) -> None:
    check_provider(provider)
    try:
        keyring.delete_password(SERVICE, provider)
    except PasswordDeleteError:
        raise KeysError(f"No {provider} key in the OS keychain.") from None
    except KeyringError:
        raise _keychain_unusable(provider) from None


def _keychain_unusable(provider: str) -> KeysError:
    return KeysError(f"The OS keychain could not be used. Set {ENV_VARS[provider]} instead.")


def redact(text: str) -> str:
    """Replace every known key, Bearer header and `key=`/`api_key=` query value with REDACTED.

    Use it on every error or log message that can hold a request or a response.
    """
    for key in sorted(_known_keys(), key=len, reverse=True):
        text = text.replace(key, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(rf"\g<1>{REDACTED}", text)
    return text


def shown(text: str) -> str:
    """`text` redacted, with every character that is not printable escaped (`\\x1b`, `\\r`, `\\n`, a bidi override),
    so it cannot move the cursor, change colours or fake a line on the terminal; tabs stay.

    Everything TerLLM shows on a terminal but an answer goes through it: the changes to approve and every notice. It
    escapes newlines too, so TerLLM's own line breaks are never in `text`: lines are shown one at a time.
    """
    return "".join(c if c.isprintable() or c == "\t" else repr(c)[1:-1] for c in redact(text))


def _known_keys() -> set[str]:
    found = set()
    for provider, env_var in ENV_VARS.items():
        with suppress(KeyringError):
            found.add(keyring.get_password(SERVICE, provider))
        found.add(os.environ.get(env_var))
    return {key for key in found if key}
