try:
    from config import SAFETY_DISCLAIMER
except ImportError:
    from AyurVision_AI.config import SAFETY_DISCLAIMER

class MedicalSafetyAgent:
    """
    Module 9: Safety & Medical Guard Agent
    Filters unsafe queries, prevents dosage prescriptions, injects pregnancy/toxicity warnings,
    and applies safety notices ONLY when specifically relevant to user query.
    """

    def __init__(self):
        self.disclaimer = SAFETY_DISCLAIMER
        self.unsafe_keywords = ["dosage", "how many grams", "how to cure", "replace medicine", "prescription", "dose"]
        self.safety_trigger_keywords = ["safe", "safety", "side effect", "pregnancy", "pregnant", "lactation", "breastfeeding", "precaution", "risk", "contraindication"]

    def apply_safety_guard(self, query: str, answer_text: str) -> dict:
        """
        Applies safety checks and appends medical disclaimers only when query asks about safety/pregnancy/dosage.
        """
        query_lower = query.lower()
        contains_dosage_query = any(k in query_lower for k in self.unsafe_keywords)
        asks_safety = any(k in query_lower for k in self.safety_trigger_keywords)

        guarded_answer = answer_text
        warnings = []

        if contains_dosage_query:
            warnings.append(
                "⚠️ **Safety Warning**: Specific medicinal dosage and prescription recommendations are not provided. "
                "Consult a licensed Ayurvedic practitioner (Vaidya) for personalized dosage advice."
            )

        final_response = guarded_answer
        if warnings:
            final_response = "\n".join(warnings) + "\n\n" + final_response

        # Include detailed safety notice ONLY if user asked about safety/pregnancy/dosage
        if asks_safety or contains_dosage_query:
            safety_box = (
                "\n\n---\n"
                "🛡️ **Medical Safety Notice**:\n"
                "• **Pregnancy & Lactation**: Consult a physician prior to consuming any herbal preparations.\n"
                "• **Traditional vs. Clinical Evidence**: Features described reflect traditional Ayurvedic texts (API/AFI). "
                "Severe or chronic medical conditions require professional medical evaluation.\n"
                f"• {self.disclaimer}"
            )
            final_response += safety_box

        return {
            "guarded_answer": final_response,
            "contains_dosage_query": contains_dosage_query,
            "warnings": warnings,
            "disclaimer_applied": asks_safety or contains_dosage_query
        }
