"""Writing files in one step: TerLLM's own files and the user's files that the agent edits."""

import os
import shutil
import tempfile
from pathlib import Path

# Read once at import, before any thread runs: the umask can only be read by setting it.
_UMASK = os.umask(0)
os.umask(_UMASK)


def write_atomic(path: Path, text: str, private: bool = False) -> None:
    """Replace `path` with `text` in one step: readers see the old file or the new one, never a part.

    The text goes to a temporary file in the same folder, is flushed to disk and renamed over `path`. A `private`
    file, as TerLLM's own files are, is readable by its owner only. Otherwise a file that is replaced keeps its
    permissions, and a new one gets the usual ones, as `open` would give it (0666 without the umask). On an error the
    temporary file is removed and `path` is left as it was. Creates the folder when needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        if not private:
            if path.exists():
                shutil.copymode(path, temp)
            else:
                os.chmod(temp, 0o666 & ~_UMASK)
        os.replace(temp, path)
    except BaseException:
        os.unlink(temp)
        raise
