from __future__ import annotations

import sys
from typing import Any

from dlpreflight import __version__
from dlpreflight.audit import audit_dataset
from dlpreflight.utils import optional_import


def build_app() -> Any:
    """Build the Typer CLI application lazily so core imports stay stdlib-only."""
    typer = optional_import("typer", "pip install dlpreflight")
    app = typer.Typer(
        name="dlpreflight",
        help="Preflight checks and runtime diagnostics for deep learning.",
        no_args_is_help=True,
    )

    @app.callback(invoke_without_command=True)
    def root(
        version: bool = typer.Option(
            False,
            "--version",
            "-V",
            help="Show DLPreflight version and exit.",
        ),
    ) -> None:
        if version:
            typer.echo(f"dlpreflight {__version__}")
            raise typer.Exit(code=0)

    @app.command()
    def audit(
        path: str = typer.Argument(..., help="Dataset directory or manifest path to audit."),
        output_format: str = typer.Option(
            "terminal",
            "--format",
            help="Output format: terminal or json.",
        ),
        html_path: str | None = typer.Option(
            None,
            "--html",
            help="Write a standalone HTML report to this path.",
        ),
        include: list[str] = typer.Option(  # noqa: B008
            None,
            "--include",
            help="Run only the specified rule code(s).",
        ),
        exclude: list[str] = typer.Option(  # noqa: B008
            None,
            "--exclude",
            help="Exclude the specified rule code(s).",
        ),
        fail_fast: bool = typer.Option(
            False,
            "--fail-fast",
            help="Stop after the first rule reports an error.",
        ),
    ) -> None:
        """Audit dataset quality and cross-split leakage."""
        if output_format not in {"terminal", "json"}:
            typer.echo("dlpreflight: --format must be either 'terminal' or 'json'.", err=True)
            raise typer.Exit(code=2)

        try:
            report = audit_dataset(
                path,
                include=set(include) if include else None,
                exclude=set(exclude) if exclude else None,
                fail_fast=fail_fast,
            )
        except (OSError, ValueError) as exc:
            typer.echo(f"dlpreflight: cannot audit dataset '{path}': {exc}", err=True)
            raise typer.Exit(code=2) from exc

        if html_path is not None:
            try:
                from dlpreflight.core.render import write_html_report

                write_html_report(report, html_path)
            except OSError as exc:
                typer.echo(f"dlpreflight: cannot write HTML report '{html_path}': {exc}", err=True)
                raise typer.Exit(code=2) from exc

        if output_format == "json":
            typer.echo(report.to_json())
        else:
            from dlpreflight.core.render import render_terminal

            render_terminal(report)
        if report.exit_code:
            raise typer.Exit(code=report.exit_code)

    @app.command()
    def preflight() -> None:
        """Explain how to run PyTorch preflight checks."""
        typer.echo(
            "PyTorch preflight runs in Python via "
            "`dlpreflight.preflight(model, train_loader, loss_fn)`. "
            "Use `dlpreflight rules --scope preflight` to list available rules."
        )

    @app.command()
    def rules(
        scope: str | None = typer.Option(
            None,
            "--scope",
            help="Filter by rule scope: audit, preflight, or doctor.",
        ),
    ) -> None:
        """List registered diagnostic rules."""
        valid_scopes = {"audit", "preflight", "doctor"}
        if scope is not None and scope not in valid_scopes:
            valid = ", ".join(sorted(valid_scopes))
            typer.echo(f"dlpreflight: --scope must be one of: {valid}.", err=True)
            raise typer.Exit(code=2)

        from dlpreflight.mcp_server import tool_list_rules

        typer.echo(f"{'CODE':<10} {'SCOPE':<10} {'NAME':<24} DESCRIPTION")
        for rule in tool_list_rules(scope):
            typer.echo(
                f"{rule['code']:<10} {rule['scope']:<10} {rule['name']:<24} "
                f"{rule['description']}"
            )

    @app.command()
    def mcp(
        transport: str = typer.Option(
            "stdio",
            "--transport",
            help="MCP transport to use.",
        ),
    ) -> None:
        """Start the optional Model Context Protocol server."""
        from dlpreflight.mcp_server import serve_mcp

        try:
            serve_mcp(transport=transport)
        except ImportError as exc:
            typer.echo(f"dlpreflight: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    return app


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint handling --version cleanly even without optional CLI extras."""
    args = sys.argv[1:] if argv is None else argv
    if args in (["--version"], ["-V"]):
        print(f"dlpreflight {__version__}")
        return 0

    app = build_app()
    try:
        return int(app(args=args, standalone_mode=False) or 0)
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
