"""Panel configuration: which models the report compares, and the text that names them.

The models come from a JSON config (configs/panel.json by default), not from the scripts,
so a panel change is one file. Report prose that names a model is generated from its labels.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Panel:
    """A loaded panel config plus the derived paths and labels the scripts need."""

    def __init__(self, cfg: dict, report: str | None = None, work_dir: str | None = None):
        self.models = {
            m["model_id"]: {"label": m["label"], "short": m.get("short", m["label"]),
                            "prose": m.get("prose", m["label"])}
            for m in cfg["panel"]
        }
        self.target = cfg["target"]
        self.reference = cfg["reference"]
        # other models put in the target's slot against the same reference; "run" names the
        # run files when it differs from model_id (two revisions of one model)
        self.comparisons = cfg.get("comparisons", [])
        # differences between two comparisons, e.g. one model after minus before a training stage
        self.contrasts = cfg.get("contrasts", [])
        # where the generated grid section is written
        self.report = Path(report or cfg["report"])
        if not self.report.is_absolute():
            self.report = ROOT / self.report
        self.work_dir = Path(work_dir) if work_dir else ROOT / "results"
        if not self.work_dir.is_absolute():
            self.work_dir = ROOT / self.work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)

        assert self.target in self.models, f"target {self.target} is not in the panel"
        assert self.reference in self.models, f"reference {self.reference} is not in the panel"
        assert len(cfg["panel"]) == len(self.models), "duplicate model_id in the panel"

    def label(self, model_id: str) -> str:
        """How tables name the model."""
        return self.models[model_id]["label"]

    def short(self, model_id: str) -> str:
        return self.models[model_id]["short"]

    def prose(self, model_id: str) -> str:
        """How running text names the model."""
        return self.models[model_id]["prose"]


def add_args(p) -> None:
    p.add_argument("--panel", default="configs/panel.json", help="panel config JSON")
    p.add_argument("--report", default=None, help="override where the grid section (docs/_grid.md) is written")
    p.add_argument("--work-dir", default=None, help="override results/ for intermediate files")


def load(args) -> Panel:
    path = Path(args.panel)
    if not path.is_absolute():
        path = ROOT / path
    return Panel(json.loads(path.read_text(encoding="utf-8")), args.report, args.work_dir)
