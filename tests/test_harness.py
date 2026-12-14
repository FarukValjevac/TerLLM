import socket
import time
import urllib.request

import pytest


def test_opening_a_socket_fails():
    with pytest.raises(RuntimeError, match="tests must not use the network"), socket.socket() as s:
        s.connect(("example.com", 443))


def test_a_request_fails_before_dns():
    with pytest.raises(RuntimeError, match="tests must not use the network"):
        urllib.request.urlopen("https://example.com", timeout=1)


def test_tests_run_in_utc():
    assert time.strftime("%Z") == "UTC"
