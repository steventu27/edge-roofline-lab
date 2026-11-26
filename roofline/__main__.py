"""Allow invoking the CLI via `python -m roofline`."""

from roofline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
