import os

import keyring
from keyring.errors import KeyringError, NoKeyringError, PasswordDeleteError

SERVICE = "terllm"
ENV_VARS = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
PRIVACY_WARNINGS = {
    "gemini": "Warning: Gemini's free tier may use your prompts, including your source code, to train its models.",
}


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
