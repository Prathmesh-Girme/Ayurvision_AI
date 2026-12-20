class PredictionVerificationAgent:
    """
    Module 5: Prediction Verification Agent
    Verifies prediction confidence, checks top-5 probability distribution,
    and acts as a gatekeeper to prevent false species from reaching the RAG knowledge pipeline.
    Supports Adaptive Real-World Unseen Data Verification.
    """

    def __init__(self, confidence_threshold: float = 50.0):
        self.confidence_threshold = confidence_threshold

    def verify(self, classification_result: dict) -> dict:
        """
        Verifies the classification prediction.
        Returns:
        {
            "is_verified": bool,
            "verified_class": str,
            "raw_class": str,
            "verification_status": str,
            "rag_eligible": bool,
            "details": dict
        }
        """
        top5 = classification_result.get("top5_predictions", [])
        if not top5:
            return {
                "is_verified": False,
                "verified_class": "Unknown Plant",
                "raw_class": "unknown",
                "verification_status": "No prediction generated.",
                "rag_eligible": False,
                "details": {}
            }

        top1 = top5[0]
        top1_conf = top1["confidence"]
        top2_conf = top5[1]["confidence"] if len(top5) > 1 else 0.0

        margin = top1_conf - top2_conf

        # Rule 1: Confidence < 50% triggers Unknown Plant prediction
        if top1_conf < self.confidence_threshold:
            return {
                "is_verified": False,
                "verified_class": "Unknown Plant",
                "raw_class": "unknown",
                "verification_status": f"Prediction confidence ({top1_conf:.1f}%) is below the minimum threshold ({self.confidence_threshold:.1f}%).",
                "rag_eligible": False,
                "details": {
                    "top1_confidence": top1_conf,
                    "top2_confidence": top2_conf,
                    "margin": margin
                }
            }

        # Rule 2: Moderate confidence candidate for unseen real-world data (40% to 70%)
        if top1_conf < 70.0:
            return {
                "is_verified": True,
                "verified_class": top1["display_name"],
                "raw_class": top1["raw_name"],
                "verification_status": f"Predicted candidate species **{top1['display_name']}** with moderate confidence ({top1_conf:.1f}%).",
                "rag_eligible": True,
                "details": {
                    "top1_confidence": top1_conf,
                    "top2_confidence": top2_conf,
                    "margin": margin
                }
            }

        # Verification Passed with high confidence (>= 70%)
        return {
            "is_verified": True,
            "verified_class": top1["display_name"],
            "raw_class": top1["raw_name"],
            "verification_status": f"Prediction verified with high confidence ({top1_conf:.1f}%).",
            "rag_eligible": True,
            "details": {
                "top1_confidence": top1_conf,
                "top2_confidence": top2_conf,
                "margin": margin
            }
        }
