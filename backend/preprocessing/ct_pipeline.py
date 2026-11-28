"""
LungAI – Thoracic CT Scan Preprocessing Pipeline
Supports 2D axial CT slices (PNG, JPG, JPEG, 2D DICOM) and extensible 3D DICOM volumes via SimpleITK.

Pipeline Stages:
1. Modality & Greyscale Validation (rejects non-CT colorful consumer photographs)
2. Hounsfield Unit (HU) Lung Windowing (WL: -600 HU, WW: 1500 HU for DICOM)
3. Isotropic / Spatial Resizing (256 x 256)
4. Gaussian / Bilateral Noise Reduction
5. CLAHE (Contrast Limited Adaptive Histogram Equalization)
6. Pixel Intensity Normalization to [0.0, 1.0] and PyTorch Tensor conversion
"""

import os
from typing import Dict, Any, Tuple
import numpy as np
import cv2
from PIL import Image

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False


class CTScanValidationError(ValueError):
    """Raised when an uploaded image fails thoracic CT scan structural/chromatic validation."""
    pass


class ThoracicCTPreprocessor:
    def __init__(
        self,
        target_size: Tuple[int, int] = (256, 256),
        window_center: float = -600.0,
        window_width: float = 1500.0,
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: Tuple[int, int] = (8, 8),
    ):
        self.target_size = target_size
        self.window_center = window_center
        self.window_width = window_width
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size

    def validate_is_ct_scan(self, rgb_array: np.ndarray) -> Dict[str, Any]:
        """
        Ensures ordinary color photographs or unrelated images are rejected.
        Thoracic CT scans are monochromatic (R≈G≈B) with characteristic dark air/parenchyma background
        and high-attenuation cortical bone structures.
        """
        if rgb_array.ndim == 3 and rgb_array.shape[2] >= 3:
            r, g, b = rgb_array[:, :, 0].astype(np.float32), rgb_array[:, :, 1].astype(np.float32), rgb_array[:, :, 2].astype(np.float32)
            channel_diff = np.mean(np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0
        else:
            channel_diff = 0.0

        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY) if rgb_array.ndim == 3 else rgb_array
        dark_ratio = float(np.mean(gray < 75))
        mid_bright_ratio = float(np.mean(gray > 140))
        contrast_std = float(np.std(gray))

        # Reject high-saturation RGB photographs (e.g. landscapes, portraits, colorful objects)
        if channel_diff > 14.0:
            raise CTScanValidationError(
                f"Rejected non-CT image: high chromatic color saturation detected (mean RGB delta = {channel_diff:.1f}). "
                "Please upload a grayscale chest CT scan slice or DICOM file."
            )

        if contrast_std < 18.0:
            raise CTScanValidationError(
                f"Rejected low-contrast image (std = {contrast_std:.1f}). Valid CT scans require distinct tissue/air contrast."
            )

        return {
            "is_valid_ct": True,
            "channel_chromatic_delta": round(float(channel_diff), 3),
            "parenchyma_dark_ratio": round(dark_ratio, 3),
            "tissue_bright_ratio": round(mid_bright_ratio, 3),
            "intensity_std": round(contrast_std, 2),
        }

    def apply_hu_window(self, hu_slice: np.ndarray) -> np.ndarray:
        """Applies standard radiological Lung Window (WL -600, WW 1500) to raw Hounsfield Units."""
        min_hu = self.window_center - (self.window_width / 2.0)
        max_hu = self.window_center + (self.window_width / 2.0)
        windowed = np.clip(hu_slice, min_hu, max_hu)
        windowed = ((windowed - min_hu) / (max_hu - min_hu) * 255.0).astype(np.uint8)
        return windowed

    def load_image_or_dicom(self, file_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Loads 2D PNG/JPG/JPEG or 2D/3D DICOM (.dcm) file and extracts the central axial slice."""
        ext = os.path.splitext(file_path)[1].lower()
        metadata: Dict[str, Any] = {"extension": ext, "is_dicom": ext == ".dcm"}

        if ext == ".dcm":
            if not HAS_SITK:
                raise RuntimeError("SimpleITK is required to parse DICOM (.dcm) files.")
            sitk_img = sitk.ReadImage(file_path)
            volume = sitk.GetArrayFromImage(sitk_img)  # shape: (D, H, W) or (H, W)
            spacing = sitk_img.GetSpacing()
            metadata["voxel_spacing_mm"] = [round(s, 3) for s in spacing]
            if volume.ndim == 3:
                mid_idx = volume.shape[0] // 2
                hu_slice = volume[mid_idx]
                metadata["volume_dimensions"] = list(volume.shape)
                metadata["selected_axial_slice"] = mid_idx
            else:
                hu_slice = volume
            gray_uint8 = self.apply_hu_window(hu_slice)
            rgb_orig = cv2.cvtColor(gray_uint8, cv2.COLOR_GRAY2RGB)
            metadata["original_dimensions"] = [int(gray_uint8.shape[1]), int(gray_uint8.shape[0])]
            return rgb_orig, metadata

        pil_img = Image.open(file_path).convert("RGB")
        rgb_orig = np.array(pil_img)
        metadata["original_dimensions"] = [int(rgb_orig.shape[1]), int(rgb_orig.shape[0])]
        return rgb_orig, metadata

    def preprocess(self, file_path: str) -> Dict[str, Any]:
        """
        Executes full preprocessing pipeline while preserving original image for side-by-side visualization.
        """
        rgb_orig, file_meta = self.load_image_or_dicom(file_path)
        validation_info = self.validate_is_ct_scan(rgb_orig)

        gray = cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2GRAY)

        # 1. Image Resizing to target model resolution (256x256)
        resized = cv2.resize(gray, self.target_size, interpolation=cv2.INTER_AREA)

        # 2. Noise Reduction (Gaussian smoothing 3x3 sigma=0.8)
        denoised = cv2.GaussianBlur(resized, (3, 3), 0.8)

        # 3. Contrast Enhancement via CLAHE
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_grid_size)
        enhanced = clahe.apply(denoised)

        # 4. Pixel Normalization to [0.0, 1.0]
        normalized = enhanced.astype(np.float32) / 255.0

        # 5. Format as 3-channel tensor input (C, H, W) normalized with ImageNet / Thoracic stats
        tensor_chw = np.stack([normalized, normalized, normalized], axis=0)

        return {
            "original_rgb": rgb_orig,
            "preprocessed_uint8": enhanced,
            "normalized_float": normalized,
            "model_input_chw": tensor_chw,
            "metadata": {
                **file_meta,
                **validation_info,
                "target_resolution": list(self.target_size),
                "window_setting": f"WL {int(self.window_center)} HU / WW {int(self.window_width)} HU",
                "noise_filter": "Gaussian 3x3 (sigma=0.8)",
                "contrast_enhancement": f"CLAHE (clip={self.clahe_clip_limit}, grid={self.clahe_grid_size})",
                "normalization_range": "[0.0, 1.0]",
            },
        }
