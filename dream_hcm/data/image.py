import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from .transforms import Medical3DAugment

def fixed_range_roi(volume, foreground, lower=-5.0, upper=5.0):
    """Clip/map the explicit ROI with fixed bounds and keep background at zero."""
    if not upper > lower:
        raise ValueError("Intensity clip upper bound must exceed lower bound.")
    valid = foreground.bool()
    if not valid.any():
        raise ValueError("Volume has no nonzero foreground.")
    result = torch.zeros_like(volume)
    values = volume[valid].clamp(float(lower), float(upper))
    result[valid] = (values - float(lower)) / float(upper - lower)
    return result


class VolumeDataset(Dataset):
    def __init__(self, table, cfg, training=False):
        self.rows = table.reset_index(drop=True)
        self.cfg = cfg
        self.augmenter = (
            Medical3DAugment(cfg["preprocess"]["augmentation_probability"])
            if training and cfg["preprocess"]["augmentation"] else None
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image_nii, mask_nii = nib.load(row.lge_path), nib.load(row.lge_gt_path)
        array = image_nii.get_fdata(dtype=np.float32)
        mask_array = mask_nii.get_fdata(dtype=np.float32)
        expected = array.shape
        if array.ndim != 3:
            raise ValueError(f"Expected 3D LGE: {row.lge_path}")
        if not np.allclose(image_nii.affine, mask_nii.affine, rtol=0, atol=1e-4):
            raise ValueError("LGE/mask affine mismatch")
        if not np.isfinite(array).all():
            raise ValueError("Non-finite image values in {}.".format(row.case_id))
        if mask_array.shape != expected or not np.isfinite(mask_array).all():
            raise ValueError("Invalid LGE mask for {}: {} != {}".format(
                row.case_id, mask_array.shape, expected
            ))

        # NIfTI is stored as (H, W, Z); the model consumes (C, D, H, W).
        image = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).unsqueeze(1)
        foreground = torch.from_numpy(
            np.ascontiguousarray((mask_array >= 1).transpose(2, 0, 1))
        ).unsqueeze(1)
        # Resample depth and in-plane dimensions to the configured D/H/W.
        image = image.transpose(0, 1).unsqueeze(0)
        foreground = foreground.transpose(0, 1).unsqueeze(0).float()
        target = tuple(self.cfg["preprocess"]["image_size"])
        image = F.interpolate(image, size=target, mode="trilinear", align_corners=False).squeeze(0)
        foreground = F.interpolate(foreground, size=target, mode="nearest").squeeze(0).bool()
        intensity_clip = self.cfg["preprocess"].get("intensity_clip", [-5.0, 5.0])
        if not isinstance(intensity_clip, (list, tuple)) or len(intensity_clip) != 2:
            raise ValueError("preprocess.intensity_clip must contain [lower, upper].")
        image = fixed_range_roi(
            image, foreground, float(intensity_clip[0]), float(intensity_clip[1])
        )
        if self.augmenter is not None:
            image = self.augmenter(image, foreground)
        return image, torch.tensor(float(row.label), dtype=torch.float32), row.case_id, row.center

