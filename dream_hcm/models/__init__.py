from .table import TableBranch
from .text import FindingsTextBranch
from ..utils import resolve


def build_model(stage, cfg, table_dim):
    m = cfg["model"]
    if stage == "table":
        return TableBranch(table_dim, **m["table"])
    if stage == "text":
        return FindingsTextBranch(resolve(m["text"]["pretrained"]), m["text"]["dropout"])
    if stage == "image":
        from .image import SwinViTClassifier
        return SwinViTClassifier(m["image"])
    raise ValueError(f"Unknown encoder {stage}")
