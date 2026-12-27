"""Hold an exclusive advisory lock until the owning file is closed."""
import os


def exclusive(stream, *, wait=False):
    if os.name == "nt":
        import msvcrt
        import time
        stream.seek(0)
        while True:
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno != 13 or not wait:
                    raise
                time.sleep(0.15)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))

