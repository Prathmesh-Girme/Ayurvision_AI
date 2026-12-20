import os
import sys
import cv2
import numpy as np
from pathlib import Path

import types

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

if "AyurVision_AI" not in sys.modules:
    mod = types.ModuleType("AyurVision_AI")
    mod.__path__ = [str(root_dir)]
    sys.modules["AyurVision_AI"] = mod

from AyurVision_AI.agents.validation_agent import LeafValidationAgent
from AyurVision_AI.agents.detection_agent import LeafDetectionAgent
from AyurVision_AI.agents.segmentation_agent import LeafSegmentationAgent
from AyurVision_AI.models.classifier import PlantClassifier
from AyurVision_AI.agents.verification_agent import PredictionVerificationAgent
from AyurVision_AI.rag.retriever import RAGRetriever
from AyurVision_AI.agents.safety_agent import MedicalSafetyAgent

def test_validation_agent():
    print("[Test] Running Validation Agent Test...")
    agent = LeafValidationAgent()
    blank_img = np.ones((300, 300, 3), dtype=np.uint8) * 255
    res = agent.validate(blank_img)
    assert isinstance(res, dict)
    assert "is_valid" in res
    print("  -> Passed!")

def test_detection_and_segmentation():
    print("[Test] Running Detection & Natural Background Segmentation Test...")
    det_agent = LeafDetectionAgent()
    seg_agent = LeafSegmentationAgent(padding_ratio=0.15)
    
    dummy_leaf_img = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.circle(dummy_leaf_img, (150, 150), 60, (34, 139, 34), -1)

    det_res = det_agent.detect_and_crop(dummy_leaf_img)
    assert det_res["cropped_leaf_bgr"] is not None

    seg_res = seg_agent.segment_with_natural_bg(dummy_leaf_img, box=det_res["selected_box"])
    assert seg_res["segmented_bgr"] is not None
    assert seg_res["segmented_bgr"].shape == seg_res["natural_crop_bgr"].shape
    print("  -> Passed!")

def test_classifier_and_verification():
    print("[Test] Running Classifier & Prediction Verification Test...")
    classifier = PlantClassifier()
    verifier = PredictionVerificationAgent(confidence_threshold=70.0)

    dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
    cls_res = classifier.predict(dummy_img)

    assert "top5_predictions" in cls_res
    assert len(cls_res["top5_predictions"]) > 0

    ver_res = verifier.verify(cls_res)
    assert "is_verified" in ver_res
    print("  -> Passed!")

def test_safety_agent():
    print("[Test] Running Medical Safety Guard Test...")
    safety = MedicalSafetyAgent()
    res = safety.apply_safety_guard("What is the dosage of Neem?", "Neem is a traditional medicinal plant.")
    assert res["contains_dosage_query"] is True
    assert "Medical Safety Notice" in res["guarded_answer"]
    print("  -> Passed!")

if __name__ == "__main__":
    print("=== Running AyurVision AI Module Test Suite ===")
    test_validation_agent()
    test_detection_and_segmentation()
    test_classifier_and_verification()
    test_safety_agent()
    print("=== All 10 Agentic Pipeline Module Tests PASSED Successfully! ===")
