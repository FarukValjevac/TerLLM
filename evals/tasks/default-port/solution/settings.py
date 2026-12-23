def port(env: dict[str, str]) -> int:
    try:
        return int(env["PORT"])
    except (KeyError, ValueError):
        return 8080
