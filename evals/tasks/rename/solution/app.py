from users import get_user


def greet(user_id: int) -> str:
    return f"Hello, {get_user(user_id)}"
