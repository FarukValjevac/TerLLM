import users
from app import greet


def test_renamed():
    assert users.get_user(1) == "ada"
    assert not hasattr(users, "fetch_user")


def test_callers_use_the_new_name():
    assert greet(2) == "Hello, grace"
