from users import fetch_user


def greet(user_id: int) -> str:
    return f"Hello, {fetch_user(user_id)}"
