from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SampleRecord:
    path: Path
    split: str
    label: str


@dataclass(slots=True)
class AuditContext:
    root: Path
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")
    max_evidence: int = 20

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        if not self.root.is_dir():
            raise ValueError(f"AuditContext.root must be an existing directory: {self.root}")
        if isinstance(self.max_evidence, bool) or not isinstance(self.max_evidence, int):
            raise TypeError("AuditContext.max_evidence must be an integer")
        if self.max_evidence < 0:
            raise ValueError("AuditContext.max_evidence must be non-negative")

    def iter_records(self) -> list[SampleRecord]:
        extensions = {extension.lower() for extension in self.extensions}
        records: list[SampleRecord] = []
        split_names = {"train": "train", "val": "val", "valid": "val", "test": "test"}
        split_dirs = [
            (entry, split_names[entry.name.lower()])
            for entry in self.root.iterdir()
            if not entry.name.startswith(".")
            and entry.is_dir()
            and entry.name.lower() in split_names
        ]

        def add_files(directory: Path, split: str, label: str) -> None:
            for path in directory.iterdir():
                if (
                    not path.name.startswith(".")
                    and path.is_file()
                    and path.suffix.lower() in extensions
                ):
                    records.append(SampleRecord(path=path, split=split, label=label))

        if split_dirs:
            for split_dir, split in sorted(split_dirs, key=lambda item: item[0].name.lower()):
                add_files(split_dir, split, "unlabeled")
                for class_dir in sorted(split_dir.iterdir(), key=lambda path: path.name.lower()):
                    if (
                        not class_dir.name.startswith(".")
                        and class_dir.is_dir()
                    ):
                        add_files(class_dir, split, class_dir.name)
        else:
            add_files(self.root, "default", "unlabeled")
            for class_dir in sorted(self.root.iterdir(), key=lambda path: path.name.lower()):
                if not class_dir.name.startswith(".") and class_dir.is_dir():
                    add_files(class_dir, "default", class_dir.name)

        return sorted(
            records,
            key=lambda record: (record.split, record.label, str(record.path).lower()),
        )
