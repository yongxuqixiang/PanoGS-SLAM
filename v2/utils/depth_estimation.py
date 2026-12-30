"""
Panoramic depth prior based on BiFuse (monocular 360 depth estimation).
Used to bootstrap the Gaussian map from the first frame.
"""

import inspect
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from typing import Optional, Tuple, Union

# Add the BiFuse submodule to the Python path
BIFUSE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "BiFuse")
if BIFUSE_PATH not in sys.path:
    sys.path.insert(0, BIFUSE_PATH)


class BiFuseDepthEstimator:
    """
    BiFuse panoramic depth estimator for 360-degree equirectangular images.
    """
    
    def __init__(
        self, 
        pretrained_path: str = "BiFuse_Pretrained.pkl",
        device: str = "cuda",
        target_height: int = 512,
        target_width: int = 1024
    ):
        """
        Initialize the BiFuse depth estimator.

        Args:
            pretrained_path: path to the pretrained weights
            device: compute device ('cuda' or 'cpu')
            target_height: input height expected by BiFuse (512)
            target_width: input width expected by BiFuse (1024)
        """
        self.device = device
        self.target_height = target_height
        self.target_width = target_width
        self.pretrained_path = pretrained_path
        self.model = None
        self.depth_mode = os.environ.get("PANOGS_DEPTH_MODE", "bifuse_fp32").strip().lower()
        if self.depth_mode not in ("random_compat", "random"):
            self._load_model()
        else:
            print(f"BiFuse skipped (PANOGS_DEPTH_MODE={self.depth_mode})")
    
    def _load_model(self):
        """Load the pretrained BiFuse model cleanly on CPU first, then transfer once to CUDA."""
        strict_bifuse = (self.depth_mode == "bifuse_fp32")
        try:
            # Import the BiFuse model
            from models.FCRN import MyModel as BiFuseModel
            
            if not os.path.exists(self.pretrained_path) and not os.path.isabs(self.pretrained_path):
                parent_candidate = os.path.join("..", self.pretrained_path)
                if os.path.exists(parent_candidate):
                    self.pretrained_path = parent_candidate
            has_ckpt = os.path.exists(self.pretrained_path)
            if not has_ckpt and strict_bifuse:
                raise FileNotFoundError(
                    f"BiFuse checkpoint required for PANOGS_DEPTH_MODE=bifuse_fp32 not found: {self.pretrained_path}"
                )
            # Skip downloading/loading ImageNet ResNet50 weights twice when checkpoint exists
            self.model = BiFuseModel(
                layers=50,
                decoder="upproj",
                output_size=None,
                in_channels=3,
                pretrained=not has_ckpt
            )
            
            if has_ckpt:
                print(f"Loading BiFuse pretrained weights: {self.pretrained_path}")
                trust_ckpt = os.environ.get("PANOGS_TRUST_BIFUSE_CKPT") == "1"
                supports_weights_only = "weights_only" in inspect.signature(torch.load).parameters
                if supports_weights_only:
                    try:
                        params = torch.load(self.pretrained_path, map_location="cpu", weights_only=True)
                    except Exception as load_err:
                        if trust_ckpt:
                            params = torch.load(self.pretrained_path, map_location="cpu", weights_only=False)
                        else:
                            raise RuntimeError(
                                f"Refusing unsafe pickle load for {self.pretrained_path}: {load_err}. "
                                "Verify the checkpoint source and set PANOGS_TRUST_BIFUSE_CKPT=1 to allow weights_only=False."
                            ) from load_err
                elif trust_ckpt:
                    params = torch.load(self.pretrained_path, map_location="cpu")
                else:
                    raise RuntimeError(
                        f"Installed PyTorch ({torch.__version__}) does not support torch.load(..., weights_only=True). "
                        "Upgrade PyTorch (>= 1.13) or verify the checkpoint source and set PANOGS_TRUST_BIFUSE_CKPT=1."
                    )
                incompat = self.model.load_state_dict(params, strict=False)
                if strict_bifuse and len(incompat.missing_keys) > 0:
                    model_keys = len(self.model.state_dict())
                    loaded_ratio = 1.0 - (len(incompat.missing_keys) / max(1, model_keys))
                    if loaded_ratio < 0.90:
                        raise RuntimeError(
                            f"BiFuse checkpoint incompatible ({len(incompat.missing_keys)}/{model_keys} keys missing)"
                        )
            else:
                print(f"Warning: pretrained weights not found: {self.pretrained_path}")
                print("Falling back to randomly initialized weights")
            
            # Single host->device transfer and eval mode
            self.model = self.model.to(self.device)
            self.model.eval()
            
            print("BiFuse model loaded")
            
        except Exception as e:
            if strict_bifuse:
                raise RuntimeError(f"Failed to load BiFuse under PANOGS_DEPTH_MODE=bifuse_fp32: {e}") from e
            print(f"Error: failed to load BiFuse model: {e}")
            print("Falling back to random depth")
            self.model = None
    
    def estimate_depth(
        self, 
        image: torch.Tensor, 
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Estimate the depth of a panoramic image.

        Args:
            image: input panorama [C, H, W] or [H, W, C], values in [0, 1]
            target_size: desired output size (height, width); uses the input size if None

        Returns:
            depth: depth map [H, W] with metric values (meters)
        """
        if self.depth_mode in ("random_compat", "random"):
            return self._random_depth_fallback(image, target_size)
        if self.model is None:
            if self.depth_mode == "bifuse_fp32":
                raise RuntimeError("BiFuse model is not loaded under PANOGS_DEPTH_MODE=bifuse_fp32")
            return self._random_depth_fallback(image, target_size)
        
        try:
            # Preprocess the image
            input_tensor = self._preprocess_image(image)
            
            # Strict FP32 inference (avoids SpherePad FP16/FP32 index_put mismatch crash!)
            autocast_ctx = (
                torch.amp.autocast("cuda", enabled=False)
                if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
                else torch.cuda.amp.autocast(enabled=False)
            )
            with torch.inference_mode(), autocast_ctx:
                # BiFuse returns three outputs: (equi_depth, cube_depth, refine_depth)
                _, _, depth_pred = self.model(input_tensor.float())
            depth_pred = depth_pred.float()
            
            # Postprocess the depth map
            depth = self._postprocess_depth(depth_pred, image, target_size)
            
            return depth
            
        except Exception as e:
            if self.depth_mode == "bifuse_fp32":
                raise RuntimeError(f"BiFuse FP32 inference failed: {e}") from e
            print(f"Warning: BiFuse depth estimation failed: {e}")
            print("Falling back to random depth")
            return self._random_depth_fallback(image, target_size)
    
    def _preprocess_image(self, image: torch.Tensor) -> torch.Tensor:
        """
        Preprocess the input image for BiFuse.

        Args:
            image: input image [C, H, W] or [H, W, C]

        Returns:
            preprocessed: preprocessed image [1, C, H, W]
        """
        # Ensure a 3D tensor
        if image.dim() == 4:
            image = image.squeeze(0)
        
        # Convert to [C, H, W]
        if image.shape[0] != 3:
            # Assume [H, W, C] layout
            image = image.permute(2, 0, 1)
        
        # Clamp to [0, 1] and resize directly on GPU (avoids 4K GPU->CPU->GPU roundtrip)
        image = torch.clamp(image.to(device=self.device, dtype=torch.float32), 0.0, 1.0)
        image_tensor = image.unsqueeze(0)
        if image_tensor.shape[2] != self.target_height or image_tensor.shape[3] != self.target_width:
            image_tensor = F.interpolate(
                image_tensor,
                size=(self.target_height, self.target_width),
                mode="area" if image_tensor.shape[2] >= self.target_height else "bilinear",
                **({} if image_tensor.shape[2] >= self.target_height else {"align_corners": False}),
            )
        return image_tensor
    
    def _postprocess_depth(
        self, 
        depth_pred: torch.Tensor, 
        original_image: torch.Tensor,
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Postprocess the raw depth prediction.

        Args:
            depth_pred: predicted depth [1, 1, H, W]
            original_image: original input image (used to infer the output size)
            target_size: desired output size

        Returns:
            depth: postprocessed depth map [H, W]
        """
        # Keep depth on GPU for fast bilinear resize (avoids 4K CPU interpolate & roundtrip)
        depth = torch.clamp(depth_pred.squeeze(), 0.0, 10.0)
        
        # Determine the target size
        if target_size is None:
            # Fall back to the original image size
            if original_image.dim() == 4:
                original_image = original_image.squeeze(0)
            
            if original_image.shape[0] == 3:  # [C, H, W]
                target_size = (original_image.shape[1], original_image.shape[2])
            else:  # [H, W, C]
                target_size = (original_image.shape[0], original_image.shape[1])
        
        # Resize to the target size on GPU
        if tuple(depth.shape) != tuple(target_size):
            depth = torch.nn.functional.interpolate(
                depth.unsqueeze(0).unsqueeze(0),
                size=target_size,
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)
        
        return depth
    
    def _random_depth_fallback(
        self, 
        image: torch.Tensor, 
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Random depth fallback (used when the network is unavailable).

        Args:
            image: input image
            target_size: desired output size

        Returns:
            depth: random depth map [H, W]
        """
        if target_size is None:
            if image.dim() == 4:
                image = image.squeeze(0)
            
            if image.dim() == 3 and image.shape[0] == 3:
                target_size = (image.shape[1], image.shape[2])
            else:
                target_size = (image.shape[0], image.shape[1])
        
        # Random depth around 2 m (std 0.3 m)
        depth = 2.0 * torch.ones(target_size)
        depth += torch.randn_like(depth) * 0.3
        depth = torch.clamp(depth, 0.5, 10.0)  # keep within a reasonable range
        
        return depth
    
    def estimate_depth_batch(
        self, 
        images: torch.Tensor, 
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        Estimate depths for a batch of images.

        Args:
            images: input images [B, C, H, W]
            target_size: desired output size

        Returns:
            depths: depth maps [B, H, W]
        """
        depths = []
        for i in range(images.shape[0]):
            depth = self.estimate_depth(images[i], target_size)
            depths.append(depth)
        
        return torch.stack(depths)


def create_depth_estimator(config: dict) -> BiFuseDepthEstimator:
    """
    Create the panoramic depth estimator from the experiment config.

    Args:
        config: full experiment config dict

    Returns:
        A BiFuseDepthEstimator instance
    """
    depth_config = config.get("depth_estimation", {})
    device = config.get("model_params", {}).get("data_device", "cuda")

    pretrained_path = depth_config.get("pretrained_path", "BiFuse_Pretrained.pkl")
    target_height = depth_config.get("target_height", 512)
    target_width = depth_config.get("target_width", 1024)

    estimator = BiFuseDepthEstimator(
        pretrained_path=pretrained_path,
        device=device,
        target_height=target_height,
        target_width=target_width
    )
    print(f"BiFuse depth estimator created (target_size={target_height}x{target_width})")
    return estimator
