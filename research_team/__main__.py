"""Allow ``python -m research_team`` to run the CLI."""

from research_team.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
