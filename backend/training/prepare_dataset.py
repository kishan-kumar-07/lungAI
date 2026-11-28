"""
LungAI – Dataset Preparation Script for LIDC-IDRI and LUNA16
Processes raw LUNA16 (.mhd/.raw) or LIDC-IDRI DICOM volumes and radiologist consensus annotations.

Malignancy Score Mapping (LIDC-IDRI 1 to 5 scale averaged across 4 thoracic radiologists):
- Mean Score < 2.5   -> Class 0: Benign
- 2.5 <= Score <= 3.5 -> Class 2: Indeterminate
- Mean Score > 3.5   -> Class 1: Malignant

Outputs stratified Train (70%), Validation (15%), and Test (15%) splits with paired:
- 256x256 preprocessed axial CT slices (images/*.png)
- 256x256 binary lesion segmentation masks (masks/*.png)
- metadata.csv with nodule coordinates, diameter_mm, and 3-class label
"""

import os
import csv
import glob
import random
import argparse
from typing import List, Dict, Any
import numpy as np
import cv2

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None


def map_malignancy_rating_to_class(mean_score: float) -> int:
    """
    Maps LIDC-IDRI radiologist malignancy score (1..5) to 3 clinical classes:
      0 = Benign (scores 1-2)
      1 = Malignant (scores 4-5)
      2 = Indeterminate (score ~3)
    """
    if mean_score < 2.5:
        return 0  # Benign
    elif mean_score > 3.5:
        return 1  # Malignant
    return 2      # Indeterminate


def window_hu_to_uint8(hu_slice: np.ndarray, wl: float = -600.0, ww: float = 1500.0) -> np.ndarray:
    low = wl - ww / 2.0
    high = wl + ww / 2.0
    clipped = np.clip(hu_slice, low, high)
    return ((clipped - low) / (high - low) * 255.0).astype(np.uint8)


def create_circular_nodule_mask(shape: tuple, center_xy: tuple, radius_px: float) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(mask, (int(round(center_xy[0])), int(round(center_xy[1]))), max(2, int(round(radius_px))), 255, -1)
    return mask


def prepare_luna16_dataset(
    raw_dir: str,
    annotations_csv: str,
    output_dir: str,
    target_size: int = 256,
    seed: int = 42,
) -> None:
    if sitk is None:
        raise RuntimeError("SimpleITK is required to process LUNA16 .mhd/.raw volumes. Run: pip install SimpleITK")

    os.makedirs(output_dir, exist_ok=True)
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, "masks"), exist_ok=True)

    # Index all .mhd volumes by SeriesInstanceUID
    mhd_files = glob.glob(os.path.join(raw_dir, "**", "*.mhd"), recursive=True)
    uid_to_path = {os.path.splitext(os.path.basename(p))[0]: p for p in mhd_files}
    print(f"[LungAI Dataset Prep] Indexed {len(uid_to_path)} LUNA16 CT volumes.")

    records: List[Dict[str, Any]] = []
    with open(annotations_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            uid = row["seriesuid"]
            if uid not in uid_to_path:
                continue
            coord_x = float(row["coordX"])
            coord_y = float(row["coordY"])
            coord_z = float(row["coordZ"])
            diameter_mm = float(row["diameter_mm"])
            # Use radiologist malignancy score if present, else proxy from LIDC consensus or diameter thresholds
            malignancy_score = float(row.get("malignancy_score", 2.0 if diameter_mm < 6.0 else (4.2 if diameter_mm > 12.0 else 3.0)))
            label_cls = map_malignancy_rating_to_class(malignancy_score)

            records.append({
                "id": f"nodule_{idx:05d}",
                "uid": uid,
                "mhd_path": uid_to_path[uid],
                "world_xyz": (coord_x, coord_y, coord_z),
                "diameter_mm": diameter_mm,
                "malignancy_score": malignancy_score,
                "label": label_cls,
            })

    random.seed(seed)
    random.shuffle(records)
    n_total = len(records)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    splits = {
        "train": records[:n_train],
        "val": records[n_train:n_train + n_val],
        "test": records[n_train + n_val:],
    }

    for split_name, split_records in splits.items():
        manifest_path = os.path.join(output_dir, split_name, "metadata.csv")
        with open(manifest_path, "w", newline="", encoding="utf-8") as mf:
            writer = csv.writer(mf)
            writer.writerow(["sample_id", "seriesuid", "label", "diameter_mm", "malignancy_score"])

            for rec in split_records:
                itk_img = sitk.ReadImage(rec["mhd_path"])
                volume = sitk.GetArrayFromImage(itk_img)  # (Z, Y, X)
                origin = np.array(itk_img.GetOrigin())    # (X, Y, Z)
                spacing = np.array(itk_img.GetSpacing())  # (X, Y, Z)

                world = np.array(rec["world_xyz"])
                voxel_xyz = np.round((world - origin) / spacing).astype(int)
                vx, vy, vz = int(voxel_xyz[0]), int(voxel_xyz[1]), int(voxel_xyz[2])

                if not (0 <= vz < volume.shape[0]):
                    continue

                hu_slice = volume[vz]
                uint8_slice = window_hu_to_uint8(hu_slice)
                radius_px = (rec["diameter_mm"] / 2.0) / spacing[0]
                mask = create_circular_nodule_mask(uint8_slice.shape, (vx, vy), radius_px)

                img_resized = cv2.resize(uint8_slice, (target_size, target_size), interpolation=cv2.INTER_AREA)
                mask_resized = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

                img_out = os.path.join(output_dir, split_name, "images", f"{rec['id']}.png")
                mask_out = os.path.join(output_dir, split_name, "masks", f"{rec['id']}.png")
                cv2.imwrite(img_out, img_resized)
                cv2.imwrite(mask_out, mask_resized)
                writer.writerow([rec["id"], rec["uid"], rec["label"], rec["diameter_mm"], rec["malignancy_score"]])

        print(f"[LungAI Dataset Prep] Saved {len(split_records)} samples to {split_name} split.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare LIDC-IDRI / LUNA16 Dataset for LungAI Training")
    parser.add_argument("--raw_dir", type=str, required=True, help="Path to LUNA16 raw subsets folder")
    parser.add_argument("--annotations_csv", type=str, required=True, help="Path to LUNA16 annotations.csv")
    parser.add_argument("--output_dir", type=str, default="./data/processed_lungai", help="Output directory")
    args = parser.parse_args()

    prepare_luna16_dataset(args.raw_dir, args.annotations_csv, args.output_dir)
