def shout(text: str) -> str:
    return text.upper() + "!"


def slugify(text: str) -> str:
    return "-".join(text.lower().split())
