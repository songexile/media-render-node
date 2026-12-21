"""POSIX advisory file locks, with a Windows no-op so imports and mypy succeed on both platforms.

The production VM is Linux. Windows CI still type-checks and imports these modules; locking there is a
no-op because the one-job-at-a-time rule is enforced by the operator on that platform.
"""

from __future__ import annotations

import sys

if sys.platform == "win32":
    LOCK_EX = 2
    LOCK_NB = 4
    LOCK_UN = 8

    def flock(fd: int, operation: int) -> None:
        """No-op on Windows (no fcntl)."""
        return None

else:
    import fcntl

    LOCK_EX = fcntl.LOCK_EX
    LOCK_NB = fcntl.LOCK_NB
    LOCK_UN = fcntl.LOCK_UN

    def flock(fd: int, operation: int) -> None:
        fcntl.flock(fd, operation)
