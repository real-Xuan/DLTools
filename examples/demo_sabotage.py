"""30-second DLPreflight sabotage demo: plants 5 silent bugs and catches all of them."""

from __future__ import annotations

import argparse
import shutil
import struct
import tempfile
import zlib
from pathlib import Path

from rich.console import Console

import dlpreflight
from dlpreflight.core.render import render_terminal


def _make_png(color: tuple[int, int, int]) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        payload = kind + data
        return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload))

    ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(color) * 4
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(row * 4))
        + chunk(b"IEND", b"")
    )


def build_sabotaged_dataset(root: Path) -> None:
    for split, color in (("train", (220, 40, 40)), ("val", (40, 120, 220))):
        (root / split / "cat").mkdir(parents=True, exist_ok=True)
        (root / split / "cat" / f"{split}_ok.png").write_bytes(_make_png(color))
    # Bug 1 (DATA001): zero-byte corrupt file
    (root / "train" / "cat" / "corrupt_empty.jpg").touch()
    # Bug 2 (DATA002): exact cross-split duplicate leaked from train -> val
    shutil.copyfile(root / "train" / "cat" / "train_ok.png", root / "val" / "cat" / "leaked.png")
    # Bug 3 (DATA004): empty class folder
    (root / "train" / "dog_empty").mkdir(parents=True, exist_ok=True)


def run_demo(save_svg: Path | None = None) -> None:
    console = Console(record=save_svg is not None, width=104)
    console.print("[bold cyan]$ python examples/demo_sabotage.py[/bold cyan]\n")

    # Stage 1: Dataset Audit (no PyTorch required)
    with tempfile.TemporaryDirectory() as tmp:
        data_root = Path(tmp) / "demo_dataset"
        build_sabotaged_dataset(data_root)
        audit_report = dlpreflight.audit_dataset(data_root)
        audit_report.target = "./demo_dataset"
        render_terminal(audit_report, console=console)

    # Stage 2: PyTorch Preflight + Training Watchdog
    import torch

    class SabotagedNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(4, 5)
            # Bug 4 (MODEL003): unused trainable branch (grad is None)
            self.dead_branch = torch.nn.Linear(4, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(x)

    torch.manual_seed(0)
    model = SabotagedNet()
    with torch.no_grad():
        # Bug 5 (MODEL002): wildly scaled weights inflate initial loss far above ln(5)
        model.head.weight.mul_(50.0)

    weights_before = [p.detach().clone() for p in model.parameters()]
    batch = (torch.randn(8, 4), torch.randint(0, 5, (8,)))
    loader = [batch, batch, batch]

    console.print()
    preflight_report = dlpreflight.preflight(model, loader, torch.nn.CrossEntropyLoss())
    render_terminal(preflight_report, console=console)

    unchanged = all(
        torch.equal(p, w) for p, w in zip(model.parameters(), weights_before, strict=True)
    )
    console.print(
        f"[green]Zero state pollution verified:[/green] model weights identical = {unchanged}"
    )

    # Stage 3: Real-time layer NaN Watchdog
    class NanSpike(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * float("nan")

    broken = torch.nn.Sequential(torch.nn.Linear(4, 4), NanSpike())
    with dlpreflight.watch(broken) as wd:
        broken(torch.ones(2, 4))
    ev = wd.events[0]
    console.print(
        f"[bold red]DOCTOR002 Watchdog caught:[/bold red] "
        f"step={ev.step} phase={ev.phase} layer={ev.layer!r} kind={ev.kind}"
    )

    if save_svg is not None:
        save_svg.parent.mkdir(parents=True, exist_ok=True)
        console.save_svg(str(save_svg), title="DLPreflight — 30s Sabotage Demo")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-svg", type=Path, default=None)
    args = parser.parse_args()
    run_demo(save_svg=args.save_svg)
