import cv2
import numpy as np
from PIL import Image

class LeafDetectionAgent:
    """
    Module 2: Leaf Detection Agent
    Detects individual leaf regions, handles multi-leaf images, and crops the dominant/clearest leaf region.
    """

    def __init__(self):
        pass

    def detect_and_crop(self, image_np: np.ndarray) -> dict:
        """
        Detect leaves in image_np (BGR format) and extract dominant leaf crop.
        Returns:
        {
            "multi_leaf_detected": bool,
            "leaf_count": int,
            "selected_box": [x, y, w, h],
            "cropped_leaf_bgr": np.ndarray,
            "boxes": [[x, y, w, h], ...]
        }
        """
        height, width, _ = image_np.shape
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        
        # Gaussian blur for noise suppression
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Otsu thresholding & Adaptive thresholding
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Color mask fallback in HSV space for leaves
        hsv = cv2.cvtColor(image_np, cv2.COLOR_BGR2HSV)
        mask_green = cv2.inRange(hsv, np.array([20, 25, 25]), np.array([95, 255, 255]))
        mask_brown = cv2.inRange(hsv, np.array([10, 25, 25]), np.array([25, 255, 255]))
        color_mask = cv2.bitwise_or(mask_green, mask_brown)

        combined_mask = cv2.bitwise_or(thresh, color_mask)

        # Morphological closing to join broken leaf segments
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = (width * height) * 0.02
        valid_boxes = []
        center_x, center_y = width / 2.0, height / 2.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                # Distance from image center penalty
                box_center_x = x + w / 2.0
                box_center_y = y + h / 2.0
                dist_from_center = np.sqrt((box_center_x - center_x)**2 + (box_center_y - center_y)**2)
                
                # Ranking score: area weighted by central position
                centrality = 1.0 - (dist_from_center / np.sqrt(width**2 + height**2))
                score = area * (0.7 + 0.3 * centrality)
                
                valid_boxes.append({
                    "box": [x, y, w, h],
                    "area": area,
                    "score": score
                })

        if not valid_boxes:
            # Fallback to full image crop if no contour passes min_area
            return {
                "multi_leaf_detected": False,
                "leaf_count": 1,
                "selected_box": [0, 0, width, height],
                "cropped_leaf_bgr": image_np,
                "boxes": [[0, 0, width, height]]
            }

        # Sort by ranking score descending
        valid_boxes.sort(key=lambda item: item["score"], reverse=True)
        selected_box = valid_boxes[0]["box"]
        x, y, w, h = selected_box

        # Extract crop with safety bounds
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        cropped_bgr = image_np[y1:y2, x1:x2].copy()

        return {
            "multi_leaf_detected": len(valid_boxes) > 1,
            "leaf_count": len(valid_boxes),
            "selected_box": selected_box,
            "cropped_leaf_bgr": cropped_bgr,
            "boxes": [item["box"] for item in valid_boxes]
        }
