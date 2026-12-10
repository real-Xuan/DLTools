from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from dlpreflight import __version__
from dlpreflight.audit import audit_dataset
from dlpreflight.config import load_config
from dlpreflight.utils import optional_import


def _configured_rules(
    values: list[str] | None, configured: tuple[str, ...] | None
) -> set[str] | None:
    if values is not None:
        return set(values)
    return set(configured) if configured is not None else None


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
            "terminal", "--format", help="Format: terminal, json, sarif, or github."
        ),
        html_path: str | None = typer.Option(None, "--html", help="Write HTML report."),
        summary_md: str | None = typer.Option(
            None, "--summary-md", help="Write a GitHub Step Summary Markdown report."
        ),
        include: list[str] = typer.Option(None, "--include", help="Run only the specified rules."),  # noqa: B008
        exclude: list[str] = typer.Option(None, "--exclude", help="Exclude specified rules."),  # noqa: B008
        fail_fast: bool | None = typer.Option(None, "--fail-fast", help="Fail on first error."),
    ) -> None:
        """Audit dataset quality and cross-split leakage."""
        if output_format not in {"terminal", "json", "sarif", "github"}:
            typer.echo("dlpreflight: --format must be terminal, json, sarif, or github.", err=True)
            raise typer.Exit(code=2)
        try:
            config_start = Path(path) if Path(path).is_dir() else Path.cwd()
            config = load_config(config_start)
            report = audit_dataset(
                path,
                include=_configured_rules(include, config.include),
                exclude=_configured_rules(exclude, config.exclude),
                fail_fast=config.fail_fast if fail_fast is None else fail_fast,
                max_evidence=config.max_evidence,
                **(
                    {
                        "plugins": config.plugins,
                        "plugin_base": config.source.parent if config.source else None,
                    }
                    if config.plugins
                    else {}
                ),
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
        if summary_md is not None:
            try:
                from dlpreflight.core.ci_render import render_markdown_summary

                summary_path = Path(summary_md)
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(render_markdown_summary(report), encoding="utf-8")
            except OSError as exc:
                typer.echo(f"dlpreflight: cannot write summary '{summary_md}': {exc}", err=True)
                raise typer.Exit(code=2) from exc
        if output_format == "json":
            typer.echo(report.to_json())
        elif output_format in {"sarif", "github"}:
            from dlpreflight.core.ci_render import render_github_annotations, render_sarif

            typer.echo(
                render_sarif(report)
                if output_format == "sarif"
                else render_github_annotations(report)
            )
        else:
            from dlpreflight.core.render import render_terminal

            render_terminal(report)
        if report.exit_code:
            raise typer.Exit(code=report.exit_code)

    @app.command()
    def preflight(
        target: str | None = typer.Argument(
            None,
            help="Optional 'file.py:factory' or 'pkg.mod:factory' target.",
        ),
        device: str | None = typer.Option(None, "--device", help="Device used for model checks."),
        output_format: str = typer.Option(
            "terminal", "--format", help="Format: terminal, json, sarif, or github."
        ),
        html_path: str | None = typer.Option(None, "--html", help="Write an HTML report."),
        summary_md: str | None = typer.Option(
            None, "--summary-md", help="Write a GitHub Step Summary Markdown report."
        ),
        include: list[str] | None = typer.Option(None, "--include", help="Rules to run."),  # noqa: B008
        exclude: list[str] | None = typer.Option(None, "--exclude", help="Rules to skip."),  # noqa: B008
        fail_fast: bool | None = typer.Option(None, "--fail-fast", help="Fail on first error."),
    ) -> None:
        """Run PyTorch preflight checks from a user-provided factory."""
        if target is None:
            typer.echo(
                "PyTorch preflight runs in Python via "
                "`dlpreflight.preflight(model, train_loader, loss_fn)`. "
                "Or run `dlpreflight preflight file.py:factory`. "
                "Use `dlpreflight rules --scope preflight` to list available rules."
            )
            return
        if output_format not in {"terminal", "json", "sarif", "github"}:
            typer.echo("dlpreflight: --format must be terminal, json, sarif, or github.", err=True)
            raise typer.Exit(code=2)
        try:
            config = load_config()
            from dlpreflight.preflight.loader import load_preflight_bundle

            bundle = load_preflight_bundle(target)
            from dlpreflight.preflight import preflight as run_preflight

            report = run_preflight(
                bundle.model,
                bundle.dataloader,
                bundle.loss_fn,
                device=device if device is not None else bundle.device,
                include=_configured_rules(include, config.include),
                exclude=_configured_rules(exclude, config.exclude),
                fail_fast=config.fail_fast if fail_fast is None else fail_fast,
                max_evidence=(
                    bundle.max_evidence if bundle.max_evidence is not None else config.max_evidence
                ),
                batch_unpacker=bundle.batch_unpacker,
                **(
                    {
                        "plugins": config.plugins,
                        "plugin_base": config.source.parent if config.source else None,
                    }
                    if config.plugins
                    else {}
                ),
            )
            if html_path is not None:
                from dlpreflight.core.render import write_html_report

                write_html_report(report, html_path)
            if summary_md is not None:
                from dlpreflight.core.ci_render import render_markdown_summary

                summary_path = Path(summary_md)
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(render_markdown_summary(report), encoding="utf-8")
            if output_format == "json":
                typer.echo(report.to_json())
            elif output_format in {"sarif", "github"}:
                from dlpreflight.core.ci_render import render_github_annotations, render_sarif

                typer.echo(
                    render_sarif(report)
                    if output_format == "sarif"
                    else render_github_annotations(report)
                )
            else:
                from dlpreflight.core.render import render_terminal

                render_terminal(report)
        except (FileNotFoundError, ValueError, TypeError, ImportError, OSError) as exc:
            typer.echo(f"dlpreflight: cannot run preflight: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        if report.exit_code:
            raise typer.Exit(code=report.exit_code)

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
        try:
            rules = tool_list_rules(scope)
        except (OSError, ValueError) as exc:
            typer.echo(f"dlpreflight: cannot load rules: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        for rule in rules:
            typer.echo(
                f"{rule['code']:<10} {rule['scope']:<10} {rule['name']:<24} {rule['description']}"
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
