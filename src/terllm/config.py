"""Loading `config.json` and resolving it into one ordered list of models.

`config.json` lives in the user config folder and has five optional fields:

- `priority`: the models to use, strongest first. Without it, `DEFAULT_PRIORITY` is used.
- `exclude`: models to remove. Excluding a model that is not in the list does nothing.
- `prefer`: models to move to the front, in the given order. A preferred model that is not in the list is added.
- `paid`: models that cost money, tried only after every free model, in the given order. An OpenRouter model without
  `:free` is paid with the same key and needs credits on the account.
- `pin`: one model to use on its own. It overrides the other fields, even `exclude`.

They combine in that order: exclude, then prefer, then paid, then pin. Exclude wins over prefer and paid; a paid
model listed in `priority` or `prefer` too still comes after every free one. A model listed twice is used once, at
its first place. Every ID is `provider/model`, split on the first `/` only, and its provider must be known.
An empty result is an error.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import platformdirs

from terllm.keys import ENV_VARS

# Strongest for coding first. Checked 2026-12-14 against openrouter.ai/api/v1/models, models.dev and
# Gemini's pricing page (free tier). glm-5.3 moved below nemotron on 2026-12-23: it answered 429 to every
# request that day, while nemotron answered.
DEFAULT_PRIORITY = (
    "gemini/gemini-4-hydrogen",
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "gemini/gemini-3.8-flash",
    "openrouter/z-ai/glm-5.3:free",
    "gemini/gemini-3.5-flash-lite",
)
FIELDS = ("priority", "prefer", "exclude", "paid", "pin")


class ConfigError(Exception):
    """A config problem the user can fix; the message names the field, or the file and line."""


@dataclass(frozen=True)
class ModelId:
    provider: str
    model: str

    @classmethod
    def parse(cls, text: str) -> Self:
        provider, _, model = text.partition("/")
        if provider not in ENV_VARS or not model:
            raise ValueError(f"'{text}' is not a provider/model ID with a known provider ({', '.join(ENV_VARS)})")
        return cls(provider, model)

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


def _default_priority() -> tuple[ModelId, ...]:
    return tuple(ModelId.parse(text) for text in DEFAULT_PRIORITY)


@dataclass(frozen=True)
class Config:
    priority: tuple[ModelId, ...] = field(default_factory=_default_priority)
    prefer: tuple[ModelId, ...] = ()
    exclude: tuple[ModelId, ...] = ()
    paid: tuple[ModelId, ...] = ()
    pin: ModelId | None = None

    def models(self) -> list[ModelId]:
        """The models to use, in order (see the module docstring for how the fields combine)."""
        if self.pin:
            return [self.pin]
        free = [m for m in dict.fromkeys([*self.prefer, *self.priority]) if m not in self.paid]
        models = [m for m in dict.fromkeys([*free, *self.paid]) if m not in self.exclude]
        if not models:
            raise ConfigError(
                "No models left to use: 'priority' and 'paid' are empty or 'exclude' removes every model."
            )
        return models


def config_path() -> Path:
    return platformdirs.user_config_path("terllm") / "config.json"


def load_config(path: Path | None = None) -> Config:
    """Read `config.json`; a missing file gives the defaults."""
    path = path or config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Config()
    except UnicodeDecodeError:
        raise ConfigError(f"{path} is not valid UTF-8 text.") from None
    except json.JSONDecodeError as error:
        raise ConfigError(
            f"{path} is not valid JSON: line {error.lineno}, column {error.colno}: {error.msg}."
        ) from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must hold a JSON object with the fields {', '.join(FIELDS)}.")
    unknown = [name for name in data if name not in FIELDS]
    if unknown:
        raise ConfigError(f"Unknown field '{unknown[0]}' in {path}. Known fields: {', '.join(FIELDS)}.")
    try:
        fields: dict[str, Any] = {name: _parse(name, value) for name, value in data.items()}
    except ValueError as error:
        raise ConfigError(f"{path}: {error}.") from None
    return Config(**fields)


def _parse(name: str, value: object) -> ModelId | tuple[ModelId, ...]:
    if name == "pin":
        if not isinstance(value, str):
            raise ValueError("'pin' must be one provider/model ID")
        return _parse_id(name, value)
    if not isinstance(value, list) or not all(isinstance(text, str) for text in value):
        raise ValueError(f"'{name}' must be a list of provider/model IDs")
    return tuple(_parse_id(name, text) for text in value)


def _parse_id(name: str, text: str) -> ModelId:
    try:
        return ModelId.parse(text)
    except ValueError as error:
        raise ValueError(f"'{name}': {error}") from None
