"""Writing files in one step: TerLLM's own files and the user's files that the agent edits."""

import os
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path


def write_atomic(path: Path, text: str) -> None:
    """Replace `path` with `text` in one step: readers see the old file or the new one, never a part.

    The text goes to a temporary file in the same folder, is flushed to disk and renamed over `path`. A file that is
    replaced keeps its permissions; a new one is readable by its owner only. On an error the temporary file is removed
    and `path` is left as it was. Creates the folder when needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        with suppress(FileNotFoundError):
            shutil.copymode(path, temp)
        os.replace(temp, path)
    except BaseException:
        os.unlink(temp)
        raise
