from settings import port


def test_port():
    assert port({"PORT": "9000"}) == 9000
    assert port({}) == 8080
    assert port({"PORT": "abc"}) == 8080
