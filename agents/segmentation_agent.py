import cv2
import numpy as np
from PIL import Image
try:
    from config import NATURAL_BG_PADDING_RATIO
except ImportError:
    from AyurVision_AI.config import NATURAL_BG_PADDING_RATIO

class LeafSegmentationAgent:
    """
    Module 3: Leaf Segmentation Agent
    Segments the detected leaf while explicitly preserving 10-20% natural background
    around the leaf boundary. Avoids plain white background replacement to prevent
    distribution shift and retain real-world generalization.
    """

    def __init__(self, padding_ratio: float = NATURAL_BG_PADDING_RATIO):
        self.padding_ratio = padding_ratio  # Default 0.15 (15% natural background padding)

    def segment_with_natural_bg(self, image_bgr: np.ndarray, box: list = None) -> dict:
        """
        Segments the leaf while preserving natural background context.
        """
        height, width, _ = image_bgr.shape

        if box is None:
            box = [0, 0, width, height]

        bx, by, bw, bh = box

        # 1. Expand bounding box to preserve 10-20% natural background
        pad_w = int(bw * self.padding_ratio)
        pad_h = int(bh * self.padding_ratio)

        crop_x1 = max(0, bx - pad_w)
        crop_y1 = max(0, by - pad_h)
        crop_x2 = min(width, bx + bw + pad_w)
        crop_y2 = min(height, by + bh + pad_h)

        natural_crop_bgr = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        c_h, c_w, _ = natural_crop_bgr.shape

        # 2. Compute soft segmentation mask for leaf outline
        gray_crop = cv2.cvtColor(natural_crop_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_crop, (5, 5), 0)

        # GrabCut initialization for high quality boundary estimation
        mask = np.zeros((c_h, c_w), np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        # Definite foreground box inside natural crop
        fg_margin_x = int(c_w * 0.1)
        fg_margin_y = int(c_h * 0.1)
        rect = (
            fg_margin_x,
            fg_margin_y,
            max(1, c_w - 2 * fg_margin_x),
            max(1, c_h - 2 * fg_margin_y)
        )

        try:
            cv2.grabCut(natural_crop_bgr, mask, rect, bgdModel, fgdModel, iterCount=3, mode=cv2.GC_INIT_WITH_RECT)
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        except Exception:
            # Fallback morphology mask if GrabCut fails
            hsv_crop = cv2.cvtColor(natural_crop_bgr, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv_crop, np.array([20, 25, 25]), np.array([95, 255, 255]))
            m2 = cv2.inRange(hsv_crop, np.array([10, 25, 25]), np.array([25, 255, 255]))
            mask2 = cv2.bitwise_or(m1, m2) // 255

        # Dilate soft mask by padding ratio to ensure 10-20% natural boundary is preserved
        kernel_size = max(5, int(min(c_h, c_w) * self.padding_ratio))
        dilation_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        natural_bg_mask = cv2.dilate(mask2, dilation_kernel, iterations=1)

        # 3. Apply soft blend: leaf + natural background retained, outer noise smoothed
        segmented_bgr = natural_crop_bgr.copy()
        
        # Soft Gaussian blur & 45% dimming outside natural boundary to create clear visual contrast on UI
        blurred_bg = cv2.GaussianBlur(natural_crop_bgr, (25, 25), 0)
        dimmed_bg = (blurred_bg * 0.55).astype(np.uint8)
        
        mask_3d = np.repeat(natural_bg_mask[:, :, np.newaxis], 3, axis=2)
        segmented_bgr = np.where(mask_3d == 1, natural_crop_bgr, dimmed_bg)

        return {
            "segmented_bgr": segmented_bgr,
            "natural_crop_bgr": natural_crop_bgr,
            "mask": natural_bg_mask,
            "crop_coords": [crop_x1, crop_y1, crop_x2 - crop_x1, crop_y2 - crop_y1]
        }
