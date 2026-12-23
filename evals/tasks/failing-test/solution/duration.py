import re


def seconds(text: str) -> int:
    """Seconds in a duration such as `1h30m`, `45s` or `2m5s`."""
    units = {"h": 3600, "m": 60, "s": 1}
    return sum(int(number) * units[unit] for number, unit in re.findall(r"(\d+)([hms])", text))
