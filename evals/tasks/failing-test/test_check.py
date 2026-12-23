from duration import seconds


def test_seconds():
    assert seconds("1h30m") == 5400
    assert seconds("2m5s") == 125
    assert seconds("45s") == 45
