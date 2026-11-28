"""Allow ``python -m skillforge`` without installation."""

from .cli import main


raise SystemExit(main())
