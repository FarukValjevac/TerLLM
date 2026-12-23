from duration import seconds


def test_seconds():
    assert seconds("1h30m") == 5400
