import cv2
import numpy as np
from PIL import Image
import io
try:
    from config import (
        MIN_LAPLACIAN_VAR,
        MIN_COLOR_SATURATION,
        MIN_LEAF_AREA_RATIO,
        MIN_IMAGE_DIMENSION
    )
except ImportError:
    from AyurVision_AI.config import (
        MIN_LAPLACIAN_VAR,
        MIN_COLOR_SATURATION,
        MIN_LEAF_AREA_RATIO,
        MIN_IMAGE_DIMENSION
    )

class LeafValidationAgent:
    """
    Module 1: Leaf Image Validation Agent
    Validates uploaded images to ensure they contain predictable leaf features
    and reject blurred, grayscale, scanned, or non-leaf photos.
    """
    
    def __init__(self):
        pass

    def validate(self, image_input) -> dict:
        """
        Validate image quality and leaf presence.
        image_input can be PIL.Image, numpy array (BGR/RGB), or bytes.
        """
        if isinstance(image_input, bytes):
            image_np = cv2.imdecode(np.frombuffer(image_input, np.uint8), cv2.IMREAD_COLOR)
        elif isinstance(image_input, Image.Image):
            image_np = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            image_np = image_input.copy()
        else:
            return {
                "is_valid": False,
                "reason": "Invalid image format provided.",
                "quality_score": 0.0,
                "details": {}
            }

        if image_np is None or image_np.size == 0:
            return {
                "is_valid": False,
                "reason": "Empty or corrupted image file.",
                "quality_score": 0.0,
                "details": {}
            }

        height, width, _ = image_np.shape

        # 1. Dimension Check
        if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
            return {
                "is_valid": False,
                "reason": f"Image resolution is too low ({width}x{height}px). Minimum required is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px.",
                "quality_score": 0.2,
                "details": {"width": width, "height": height}
            }

        # 2. Blur Check (Laplacian Variance)
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if laplacian_var < MIN_LAPLACIAN_VAR:
            return {
                "is_valid": False,
                "reason": f"Image is too blurry (Blur Score: {laplacian_var:.1f}). Please upload a clear, focused leaf photo.",
                "quality_score": round(min(laplacian_var / MIN_LAPLACIAN_VAR, 0.9), 2),
                "details": {"blur_variance": laplacian_var}
            }

        # 3. Grayscale / Saturation Check
        hsv = cv2.cvtColor(image_np, cv2.COLOR_BGR2HSV)
        saturation_mean = float(hsv[:, :, 1].mean())
        if saturation_mean < MIN_COLOR_SATURATION:
            return {
                "is_valid": False,
                "reason": "Image appears to be grayscale, monochrome, or a scanned document. Please upload a full-color leaf photograph.",
                "quality_score": 0.3,
                "details": {"mean_saturation": saturation_mean}
            }

        # 4. Foliage & Leaf Feature Check (HSV Green/Vegetation & Contour Analysis)
        # Broad range for green foliage & yellow/brownish medicinal leaves
        lower_green1 = np.array([25, 30, 30])
        upper_green1 = np.array([90, 255, 255])
        
        # Additional broad range for dried / brownish medicinal leaves
        lower_brown = np.array([10, 30, 30])
        upper_brown = np.array([25, 255, 255])

        mask_green = cv2.inRange(hsv, lower_green1, upper_green1)
        mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
        mask_leaf = cv2.bitwise_or(mask_green, mask_brown)

        total_pixels = height * width
        leaf_pixels = np.count_nonzero(mask_leaf)
        leaf_ratio = leaf_pixels / float(total_pixels)

        # Morphological edge check for botanical structures
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = np.count_nonzero(edges) / float(total_pixels)

        if leaf_ratio < MIN_LEAF_AREA_RATIO and edge_ratio < 0.02:
            return {
                "is_valid": False,
                "reason": "No leaf structure or vegetation detected in the uploaded image. Please ensure the leaf is clearly visible.",
                "quality_score": 0.35,
                "details": {"leaf_ratio": leaf_ratio, "edge_ratio": edge_ratio}
            }

        # Quality Score Calculation
        blur_factor = min(laplacian_var / 300.0, 1.0)
        sat_factor = min(saturation_mean / 100.0, 1.0)
        quality_score = round((blur_factor * 0.5 + sat_factor * 0.3 + min(leaf_ratio * 2.0, 1.0) * 0.2), 2)

        return {
            "is_valid": True,
            "reason": "Valid leaf image detected.",
            "quality_score": quality_score,
            "details": {
                "width": width,
                "height": height,
                "blur_variance": round(laplacian_var, 2),
                "mean_saturation": round(saturation_mean, 2),
                "leaf_area_ratio": round(leaf_ratio, 4)
            }
        }
