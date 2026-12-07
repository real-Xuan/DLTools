from __future__ import annotations

import sys
from typing import Any

from dltools import __version__
from dltools.utils import optional_import


def build_app() -> Any:
    """Build the Typer CLI application lazily so core imports stay stdlib-only."""
    typer = optional_import("typer", "pip install dltools")
    app = typer.Typer(
        name="dltools",
        help="Preflight checks and runtime diagnostics for deep learning.",
        no_args_is_help=True,
    )

    @app.callback(invoke_without_command=True)
    def root(
        version: bool = typer.Option(
            False,
            "--version",
            "-V",
            help="Show DLTools version and exit.",
        ),
    ) -> None:
        if version:
            typer.echo(f"dltools {__version__}")
            raise typer.Exit(code=0)

    @app.command()
    def audit(
        path: str = typer.Argument(..., help="Dataset directory or manifest path to audit."),
    ) -> None:
        """Audit dataset quality and cross-split leakage (planned in M1)."""
        typer.echo(f"[M1 pending] `dltools audit` for '{path}' is specified in docs/specs/T04.")
        raise typer.Exit(code=2)

    @app.command()
    def preflight() -> None:
        """Run PyTorch preflight checks (planned in M2)."""
        typer.echo("[M2 pending] `dltools preflight` will arrive in Milestone M2.")
        raise typer.Exit(code=2)

    @app.command()
    def rules() -> None:
        """List registered diagnostic rules (planned in M1)."""
        typer.echo("[M1 pending] Built-in rule listing will be wired in M1 (T04).")
        raise typer.Exit(code=2)

    return app


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint handling --version cleanly even without optional CLI extras."""
    args = sys.argv[1:] if argv is None else argv
    if args in (["--version"], ["-V"]):
        print(f"dltools {__version__}")
        return 0

    app = build_app()
    app(args=args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
