from text import shout, slugify


def test_slugify():
    assert slugify("  Hello   World ") == "hello-world"
    assert slugify("one") == "one"


def test_shout_still_works():
    assert shout("hi") == "HI!"
