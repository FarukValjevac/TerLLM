import os
import re
from collections.abc import Collection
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
    """Store `key`, stripped; a key with whitespace or control characters inside is a broken paste and is refused."""
    check_provider(provider)
    key = key.strip()
    if not key or not key.isprintable() or any(character.isspace() for character in key):
        raise KeysError(
            f"That is not a {provider} key: it is empty or has spaces or control characters. Paste the key alone."
        )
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


def redact(text: str, known: Collection[str] | None = None) -> str:
    """Replace every known key, Bearer header and `key=`/`api_key=` query value with REDACTED.

    Use it on every error or log message that can hold a request or a response. `known` is the keys from
    `known_keys()`, for a caller that redacts many pieces at once; without it they are looked up again.
    """
    for key in sorted(known_keys() if known is None else known, key=len, reverse=True):
        text = text.replace(key, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(rf"\g<1>{REDACTED}", text)
    return text


def without_keys() -> dict[str, str]:
    """The environment without the provider key variables, for every process TerLLM starts."""
    return {name: value for name, value in os.environ.items() if name not in ENV_VARS.values()}


def shown(text: str, known: Collection[str] | None = None) -> str:
    """`text` redacted, with every character that is not printable escaped (`\\x1b`, `\\r`, `\\n`, a bidi override),
    so it cannot move the cursor, change colours or fake a line on the terminal; tabs stay.

    Everything TerLLM shows on a terminal but an `ask` answer goes through it: the changes to approve, every notice and
    the session's answers. It escapes newlines too, so TerLLM's own line breaks are never in `text`: lines are shown
    one at a time, a streamed answer line in whole words (cut at a space or tab), so a key is never split. `known` is
    passed on to `redact`.
    """
    return "".join(c if c.isprintable() or c == "\t" else repr(c)[1:-1] for c in redact(text, known))


def known_keys() -> set[str]:
    """The keys set in the keychain or the environment."""
    found = set()
    for provider, env_var in ENV_VARS.items():
        with suppress(KeyringError):
            found.add(keyring.get_password(SERVICE, provider))
        found.add(os.environ.get(env_var))
    return {key for key in found if key}
