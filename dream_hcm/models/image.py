import inspect
import hashlib
import pickle

import torch
from monai.networks.nets.swin_unetr import SwinTransformer as SwinViT
from monai.utils import ensure_tuple_rep
from torch import nn

from ..utils import resolve


class SwinViTClassifier(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        feature_size = int(cfg["feature_size"])
        self.backbone = SwinViT(
            in_chans=1,
            embed_dim=feature_size,
            window_size=ensure_tuple_rep(7, 3),
            patch_size=ensure_tuple_rep(2, 3),
            depths=[2, 2, 2, 2],
            num_heads=[3, 6, 12, 24],
            mlp_ratio=4.0,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=float(cfg["drop_path"]),
            norm_layer=nn.LayerNorm,
            use_checkpoint=bool(cfg["gradient_checkpointing"]),
            spatial_dims=3,
        )
        channels = feature_size * 16
        self.feature_dim = channels
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, 8),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(float(cfg["dropout"])),
            nn.Linear(8, 1),
        )

    def features(self, image):
        deepest = self.backbone(image.contiguous())[-1]
        features = self.pool(deepest).flatten(1)
        return features

    def forward(self, image):
        features = self.features(image)
        return self.head(features).squeeze(1), features

    def load_pretrained(self, path, expected_sha256=None):
        path = resolve(path)
        if not path.exists():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual_sha256 = digest.hexdigest()
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise ValueError("Pretrained checkpoint SHA-256 mismatch: {}".format(path))
        load_kwargs = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            load_kwargs["weights_only"] = True
        try:
            checkpoint = torch.load(path, **load_kwargs)
        except pickle.UnpicklingError:
            if not expected_sha256 or actual_sha256 != expected_sha256:
                raise
            # The official 2022 checkpoint uses legacy objects unsupported by
            # older weights-only readers. Its exact known hash was checked above.
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("Pretrained checkpoint must contain a state dictionary.")
        state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        if not isinstance(state, dict):
            raise ValueError("Cannot find a state dictionary in {}.".format(path))

        target = self.backbone.state_dict()
        compatible = {}
        for raw_key, value in state.items():
            if not torch.is_tensor(value):
                continue
            key = raw_key
            for prefix in ("module.", "model."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            if "swinViT." in key:
                key = key.split("swinViT.", 1)[1]
            elif key.startswith("backbone."):
                key = key[len("backbone."):]
            # The official 2022 checkpoint predates MONAI's MLP attribute rename.
            key = key.replace(".mlp.fc1.", ".mlp.linear1.")
            key = key.replace(".mlp.fc2.", ".mlp.linear2.")
            if key in target and target[key].shape == value.shape:
                compatible[key] = value

        covered = sum(t.numel() for t in compatible.values())
        total = sum(t.numel() for t in target.values())
        coverage = covered / total
        if coverage < 0.90:
            raise ValueError(
                "Pretrained backbone coverage is only {:.1%}; refusing partial loading from {}.".format(coverage, path)
            )
        missing, unexpected = self.backbone.load_state_dict(compatible, strict=False)
        return {
            "loaded": True,
            "path": str(path),
            "sha256": actual_sha256,
            "coverage": coverage,
            "matched_tensors": len(compatible),
            "missing": list(missing),
            "unexpected": list(unexpected),
        }
