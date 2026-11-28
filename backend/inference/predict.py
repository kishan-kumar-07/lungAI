"""
LungAI – Model Inference & Checkpoint Integration Layer
Loads actual trained `.pth` weights from `backend/checkpoints/lungai_hybrid_best.pth`.

Academic Integrity & Safety Policy:
- Never pretends a model is trained when no checkpoint exists.
- If trained weights are present, runs genuine PyTorch forward pass + Grad-CAM backprop.
- If trained weights are absent, explicitly sets `trained_weights_loaded = False` and `mode = "DEMO_MODE"`,
  never presenting simulated outputs as genuine clinical predictions.
"""

import os
from typing import Dict, Any
import numpy as np
import torch

from backend.preprocessing.ct_pipeline import ThoracicCTPreprocessor
from backend.models.architecture import ResNet50UNetJointModel, HybridCNNSwinLungModel, GradCAMExtractor, CLASS_NAMES


class LungAIInferenceEngine:
    def __init__(self, checkpoint_path: str = "backend/checkpoints/lungai_hybrid_best.pth"):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.preprocessor = ThoracicCTPreprocessor(target_size=(256, 256))
        self.model = None
        self.gradcam = None
        self.trained_weights_loaded = False
        self.architecture_name = "ResNet50 + U-Net (Hybrid Swin Ready)"
        self._try_load_checkpoint()

    def _try_load_checkpoint(self) -> None:
        if os.path.exists(self.checkpoint_path):
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            arch = ckpt.get("architecture", "resnet_unet")
            if arch == "hybrid_swin":
                self.model = HybridCNNSwinLungModel(num_classes=3, pretrained=False).to(self.device)
                self.architecture_name = "Hybrid ResNet50 + Swin Transformer + U-Net"
                self.gradcam = GradCAMExtractor(self.model.cnn_branch)
            else:
                self.model = ResNet50UNetJointModel(num_classes=3, pretrained=False).to(self.device)
                self.architecture_name = "ResNet50 + U-Net Joint Pipeline"
                self.gradcam = GradCAMExtractor(self.model)

            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
            self.trained_weights_loaded = True

    def analyze_ct_slice(self, file_path: str) -> Dict[str, Any]:
        prep = self.preprocessor.preprocess(file_path)

        if not self.trained_weights_loaded or self.model is None:
            return {
                "trained_weights_loaded": False,
                "mode": "DEMO_MODE",
                "model_status": "DEMO MODE — No trained .pth weights found at backend/checkpoints/lungai_hybrid_best.pth",
                "preprocessing": prep["metadata"],
                "segmentation_available": False,
                "notice": (
                    "Trained model checkpoint is not yet present. Any preview visualization shown in Demo Mode "
                    "is strictly an algorithmic intensity demonstration and MUST NOT be interpreted as a trained AI prediction."
                ),
            }

        input_tensor = torch.from_numpy(prep["model_input_chw"]).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(input_tensor)
            probs = out["cls_probs"][0].cpu().numpy()
            seg_mask = (out["seg_mask"][0, 0].cpu().numpy() > 0.5).astype(np.uint8)

        cam_heatmap, pred_idx = self.gradcam.generate_heatmap(input_tensor)

        return {
            "trained_weights_loaded": True,
            "mode": "TRAINED_INFERENCE",
            "model_status": f"Trained Checkpoint Loaded ({self.architecture_name})",
            "predicted_class": CLASS_NAMES[pred_idx],
            "probabilities": {
                "Benign": round(float(probs[0]) * 100.0, 2),
                "Malignant": round(float(probs[1]) * 100.0, 2),
                "Indeterminate": round(float(probs[2]) * 100.0, 2),
            },
            "preprocessing": prep["metadata"],
            "segmentation_mask_shape": list(seg_mask.shape),
            "gradcam_shape": list(cam_heatmap.shape),
        }
