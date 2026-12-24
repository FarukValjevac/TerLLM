import json

import pytest

from terllm import config
from terllm.config import Config, ConfigError, ModelId

A = ModelId("gemini", "a")
B = ModelId("openrouter", "vendor/b:free")
C = ModelId("gemini", "c")
D = ModelId("openrouter", "vendor/d:free")
PRIORITY = (A, B, C)


@pytest.mark.parametrize(
    ("prefer", "exclude", "pin", "expected"),
    [
        pytest.param((), (), None, [A, B, C], id="nothing-keeps-the-priority-order"),
        pytest.param((C,), (), None, [C, A, B], id="prefer-moves-to-the-front"),
        pytest.param((C, B), (), None, [C, B, A], id="prefer-keeps-its-own-order"),
        pytest.param((D,), (), None, [D, A, B, C], id="prefer-adds-a-model-not-in-the-priority"),
        pytest.param((), (B,), None, [A, C], id="exclude-removes"),
        pytest.param((), (D,), None, [A, B, C], id="exclude-of-a-model-not-in-the-priority-does-nothing"),
        pytest.param((), (), B, [B], id="pin-uses-one-model-only"),
        pytest.param((), (), D, [D], id="pin-of-a-model-not-in-the-priority"),
        pytest.param((C,), (A,), None, [C, B], id="prefer-and-exclude"),
        pytest.param((C,), (C,), None, [A, B], id="exclude-wins-over-prefer"),
        pytest.param((C,), (), A, [A], id="pin-wins-over-prefer"),
        pytest.param((), (A,), A, [A], id="pin-wins-over-exclude"),
        pytest.param((C,), (B,), A, [A], id="pin-wins-over-prefer-and-exclude"),
    ],
)
def test_options_combine_exclude_then_prefer_then_pin(prefer, exclude, pin, expected):
    assert Config(PRIORITY, prefer, exclude, pin=pin).models() == expected


@pytest.mark.parametrize(
    ("prefer", "exclude", "paid", "pin", "expected"),
    [
        pytest.param((), (), (D,), None, [A, B, C, D], id="paid-comes-after-every-free-model"),
        pytest.param((D,), (), (D,), None, [A, B, C, D], id="a-preferred-paid-model-still-comes-last"),
        pytest.param((), (), (B, D), None, [A, C, B, D], id="a-paid-model-in-the-priority-moves-to-the-end"),
        pytest.param((), (D,), (D,), None, [A, B, C], id="exclude-wins-over-paid"),
        pytest.param((), (), (D,), A, [A], id="pin-wins-over-paid"),
    ],
)
def test_paid_models_come_after_every_free_one(prefer, exclude, paid, pin, expected):
    assert Config(PRIORITY, prefer, exclude, paid, pin).models() == expected


def test_paid_models_alone_are_enough():
    assert Config((), paid=(D,)).models() == [D]


def test_a_model_listed_twice_is_used_once_at_its_first_place():
    assert Config((A, B, A)).models() == [A, B]


@pytest.mark.parametrize(
    ("priority", "exclude"),
    [pytest.param((), (), id="empty-priority"), pytest.param(PRIORITY, PRIORITY, id="everything-excluded")],
)
def test_an_empty_result_is_an_error(priority, exclude):
    with pytest.raises(ConfigError, match="No models left"):
        Config(priority, exclude=exclude).models()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("gemini/gemini-x", ModelId("gemini", "gemini-x")),
        (
            "openrouter/meta-llama/llama-3.3-70b-instruct:free",
            ModelId("openrouter", "meta-llama/llama-3.3-70b-instruct:free"),
        ),
    ],
)
def test_model_ids_split_on_the_first_slash_only(text, expected):
    model = ModelId.parse(text)
    assert model == expected
    assert str(model) == text


@pytest.mark.parametrize("text", ["gemini", "gemini/", "/model", "openai/gpt-x", ""])
def test_a_malformed_id_or_an_unknown_provider_is_rejected(text):
    with pytest.raises(ValueError, match="known provider"):
        ModelId.parse(text)


def test_the_default_priority_is_valid_ids_across_both_providers():
    models = Config().models()
    assert len(models) == len(config.DEFAULT_PRIORITY) >= 2
    assert {model.provider for model in models} == {"gemini", "openrouter"}


def test_the_config_file_is_in_the_terllm_config_folder():
    path = config.config_path()
    assert (path.parent.name, path.name) == ("terllm", "config.json")


def _write(tmp_path, content):
    path = tmp_path / "config.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content, indent=2), encoding="utf-8")
    return path


def test_a_missing_file_gives_the_defaults(tmp_path):
    assert config.load_config(tmp_path / "config.json") == Config()


def test_a_file_without_priority_applies_its_options_to_the_defaults(tmp_path):
    default = Config().models()
    path = _write(tmp_path, {"exclude": [str(default[0])], "prefer": [str(default[-1])]})
    assert config.load_config(path).models() == [default[-1], *default[1:-1]]


def test_every_field_is_read(tmp_path):
    path = _write(
        tmp_path,
        {
            "priority": ["gemini/a", "openrouter/vendor/b:free"],
            "prefer": ["gemini/c"],
            "exclude": ["openrouter/vendor/d:free"],
            "paid": ["openrouter/vendor/paid"],
            "pin": "gemini/a",
        },
    )
    assert config.load_config(path) == Config((A, B), (C,), (D,), (ModelId("openrouter", "vendor/paid"),), A)


def test_an_unknown_field_is_named(tmp_path):
    path = _write(tmp_path, {"priority": ["gemini/a"], "priorty": ["gemini/a"]})
    with pytest.raises(
        ConfigError, match=r"Unknown field 'priorty'.*Known fields: priority, prefer, exclude, paid, pin"
    ):
        config.load_config(path)


def test_malformed_json_names_the_line(tmp_path):
    path = _write(tmp_path, '{\n  "priority": ["gemini/a",]\n}\n')
    with pytest.raises(ConfigError, match=r"not valid JSON: line 2, column"):
        config.load_config(path)


def test_a_file_that_is_not_utf8_is_an_error(tmp_path):
    path = tmp_path / "config.json"
    path.write_bytes(b'{"priority": ["\xff"]}')
    with pytest.raises(ConfigError, match="not valid UTF-8"):
        config.load_config(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (["gemini/a"], "must hold a JSON object"),
        ({"priority": "gemini/a"}, "'priority' must be a list of provider/model IDs"),
        ({"prefer": [1]}, "'prefer' must be a list of provider/model IDs"),
        ({"exclude": None}, "'exclude' must be a list of provider/model IDs"),
        ({"pin": ["gemini/a"]}, "'pin' must be one provider/model ID"),
        ({"exclude": ["gemini/a", "openai/gpt-x"]}, "'exclude': 'openai/gpt-x' is not a provider/model ID"),
        ({"pin": "gemini"}, "'pin': 'gemini' is not a provider/model ID"),
    ],
)
def test_a_wrong_value_names_the_field(tmp_path, content, message):
    with pytest.raises(ConfigError, match=message):
        config.load_config(_write(tmp_path, content))
