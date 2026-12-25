"""Run v1 serving commands through the same launcher as `hibana`."""

from __future__ import annotations

import sys


def main() -> int:
    from hibana import cli

    if sys.argv[1:2] not in (["serve"], ["engine"]):
        sys.exit("python -m hibana.v1 serve | engine; every other command is the same under `hibana`")
    return cli.main()


if __name__ == "__main__":
    raise SystemExit(main())
