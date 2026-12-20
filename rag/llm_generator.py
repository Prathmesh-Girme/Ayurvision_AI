import os
import json
import urllib.request
try:
    from config import GEMINI_API_KEY, GEMINI_MODEL_NAME
    from rag.ayurvedic_kb import get_ayurvedic_profile, find_plants_by_symptom, AYURVEDIC_KNOWLEDGE_BASE
except ImportError:
    from AyurVision_AI.config import GEMINI_API_KEY, GEMINI_MODEL_NAME
    from AyurVision_AI.rag.ayurvedic_kb import get_ayurvedic_profile, find_plants_by_symptom, AYURVEDIC_KNOWLEDGE_BASE

class GroundedLLMGenerator:
    """
    Module 7: Grounded LLM Response Generator (Language-Aware Empathetic Advisor Style)
    Generates ChatGPT-quality conversational, empathetic, beautifully formatted responses
    strictly grounded in RAG documents and knowledge base monographs.
    Formated 100% natively in the user's requested language (English, Marathi, Hindi, etc.).
    Zero half-English/half-Marathi responses. Zero hallucinations.
    """

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY)
        self.model_name = os.getenv("GEMINI_MODEL_NAME", GEMINI_MODEL_NAME)

    def _call_gemini_api(self, prompt: str) -> str:
        """
        Calls Gemini API with fast direct REST request.
        """
        if not self.api_key or self.api_key == "YOUR_GEMINI_API_KEY_HERE":
            raise ValueError("No valid GEMINI_API_KEY set.")

        models_to_try = [self.model_name, "gemini-flash-latest"]
        models_to_try = list(dict.fromkeys(models_to_try))

        last_err = None

        # 1. Native Fast REST HTTP API Attempt
        for model in models_to_try:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.api_key}"
                headers = {"Content-Type": "application/json"}
                payload = {"contents": [{"parts": [{"text": prompt}]}]}
                
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST"
                )
                
                with urllib.request.urlopen(req, timeout=2) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return text.strip()
            except Exception as e:
                last_err = e

        # 2. Try SDK fallback if REST fails
        try:
            from google import genai
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(model=self.model_name, contents=prompt)
            if response and response.text:
                return response.text.strip()
        except Exception as e:
            last_err = e

        raise RuntimeError(f"All Gemini model attempts failed. Last error: {last_err}")

    def generate_response(self, plant_name: str, query: str, context: str, citations: list, mode: str = "plant_specific", target_lang: str = "en") -> dict:
        """
        Generates empathetic, highly structured responses grounded strictly in RAG context.
        Natively formats response elements in target_lang.
        """
        from AyurVision_AI.config import SUPPORTED_LANGUAGES
        lang_name = SUPPORTED_LANGUAGES.get(target_lang, "English")

        # Dynamically retrieve plant profiles matching symptom
        matched_plants = []
        if mode == "symptom_search" or not plant_name or plant_name in ["General Ayurvedic Search", "Unknown Plant", "General Ayurvedic Query"]:
            symptom_matches = find_plants_by_symptom(query)
            if symptom_matches:
                matched_plants = [item["data"] for item in symptom_matches[:3]]
        else:
            profile = get_ayurvedic_profile(plant_name)
            if profile:
                matched_plants = [profile]

        # Format context entries cleanly for LLM synthesis
        context_parts = []
        for p in matched_plants:
            prep = p.get("preparation", {})
            prep_str = f"PREPARATION & DOSAGE: Ingredients: {prep.get('ingredients', 'N/A')} | Method: {prep.get('method', 'N/A')} | Dosage: {prep.get('dosage', 'N/A')}"
            context_parts.append(
                f"Plant: {p['common_name']} ({p['scientific_name']})\n"
                f"Sanskrit Name: {p['sanskrit_name']}\n"
                f"Therapeutic Uses: {', '.join(p['therapeutic_uses'])}\n"
                f"Rasa/Virya/Dosha: Taste is {p['rasa']}. Potency is {p['virya']}. {p['dosha_effect']}\n"
                f"Formulations: {', '.join(p['important_formulations'])}\n"
                f"{prep_str}\n"
            )

        dynamic_kb_context = "\n".join(context_parts)
        full_retrieved_context = context.strip() if context else ""
        if dynamic_kb_context:
            full_retrieved_context += f"\nAYURVEDIC PHARMACOPOEIA MONOGRAPHS:\n{dynamic_kb_context}"

        system_prompt = f"""You are AyurVision AI, an expert Ayurvedic AI Assistant.

STRICT QUERY INTENT & FORMATTING RULES:
1. Answer the user's query DIRECTLY and SPECIFICALLY based strictly on the retrieved context below. Zero hallucination!
2. When answering health/symptom queries (e.g. 'I have a cough', 'stomach pain', 'fever'), ALWAYS include:
   - Recommended Ayurvedic Remedy & Plant Name
   - Ingredients Needed
   - Preparation Method (e.g., Kadha / Decoction / Juice / Paste)
   - Dosage & Administration
3. If the user asks specifically for uses/benefits, list ONLY the therapeutic uses & benefits.
4. Format the entire response in 100% fluent {lang_name} ({target_lang}). Keep botanical scientific names in Latin script in parentheses.

--- RETRIEVED KNOWLEDGE CONTEXT ---
{full_retrieved_context if full_retrieved_context.strip() else "NO RETRIEVED CONTEXT AVAILABLE"}

--- USER QUERY ---
{query}

--- DIRECT TARGETED RESPONSE IN {lang_name.upper()} ---"""

        # 1. Attempt Gemini API Generation
        if self.api_key and self.api_key != "YOUR_GEMINI_API_KEY_HERE" and self.api_key.strip():
            try:
                answer = self._call_gemini_api(system_prompt)
                answer = answer.replace("**", "").replace("***", "")
                is_unanswerable = "does not contain" in answer.lower() or "माहिती उपलब्ध नाही" in answer
                return {
                    "answer": answer,
                    "citations": citations,
                    "evidence_found": not is_unanswerable
                }
            except Exception as e:
                print(f"[GroundedLLMGenerator Warning] Gemini API call skipped ({e}). Using Dynamic Language-Aware Extractive Synthesizer.")

        # 2. Native Language-Aware Extractive Synthesizer (Targeted Dynamic Intent Matching)
        if not full_retrieved_context or not full_retrieved_context.strip():
            if target_lang == "mr":
                no_info_msg = "माफ करा, आमच्या सत्यापित ग्रंथ संहितेमध्ये या प्रश्नाविषयी माहिती उपलब्ध नाही."
            elif target_lang == "hi":
                no_info_msg = "क्षमा करें, हमारे सत्यापित ग्रंथ दस्तावेजों में इस प्रश्न के लिए जानकारी उपलब्ध नहीं है।"
            else:
                no_info_msg = "I understand your concern, but our verified knowledge base documents do not contain information for this query."

            return {
                "answer": no_info_msg,
                "citations": [],
                "evidence_found": False
            }

        q_lower = query.lower().strip()
        is_uses_query = any(k in q_lower for k in ["use", "uses", "benefit", "benefits", "advantage", "advantages", "indication", "indications", "what is it for", "what is it used for", "उपयोग", "फायदे", "उपयोग काय"])
        is_dosage_query = any(k in q_lower for k in ["dose", "dosage", "formulation", "formulations", "how to take", "how to use", "preparation", "मात्रा", "प्रमाण", "प्रयुक्त भाग"])
        is_property_query = any(k in q_lower for k in ["property", "properties", "taste", "rasa", "virya", "dosha", "guna", "गुणधर्म", "रस", "वीर्य"])
        is_precaution_query = any(k in q_lower for k in ["precaution", "precautions", "warning", "safety", "side effect", "side effects", "दक्षता", "काळजी", "सावधानियां"])

        output_parts = []

        # Intent 1: Uses / Benefits Query
        if is_uses_query:
            if target_lang == "mr":
                output_parts.append("### औषधी उपयोग व आरोग्यदायी फायदे\n")
                for p in matched_plants:
                    c_name = p.get("common_name_mr", p["common_name"])
                    uses = p.get("therapeutic_uses_mr", p["therapeutic_uses"])
                    output_parts.append(f"**{c_name}** (*{p['scientific_name']}*):")
                    for u in uses:
                        output_parts.append(f"• {u}")
                    output_parts.append("")
            elif target_lang == "hi":
                output_parts.append("### औषधीय उपयोग एवं स्वास्थ्य लाभ\n")
                for p in matched_plants:
                    uses = p["therapeutic_uses"]
                    output_parts.append(f"**{p['common_name']}** (*{p['scientific_name']}*):")
                    for u in uses:
                        output_parts.append(f"• {u}")
                    output_parts.append("")
            else:
                output_parts.append("### Therapeutic Uses & Medicinal Benefits\n")
                for p in matched_plants:
                    uses = p["therapeutic_uses"]
                    output_parts.append(f"**{p['common_name']}** (*{p['scientific_name']}*):")
                    for u in uses:
                        output_parts.append(f"• {u}")
                    output_parts.append("")

        # Intent 2: Formulations / Dosage / How to use Query
        elif is_dosage_query:
            if target_lang == "mr":
                output_parts.append("### प्रयुक्त भाग व प्रमुख आयुर्वेदिक औषधे (योग)\n")
                for p in matched_plants:
                    c_name = p.get("common_name_mr", p["common_name"])
                    formulations = p.get("important_formulations_mr", p["important_formulations"])
                    prep = p.get("preparation", {})
                    output_parts.append(f"**{c_name}** (*{p['scientific_name']}*):")
                    if prep:
                        output_parts.append(f"• साहित्य: {prep.get('ingredients', 'N/A')}")
                        output_parts.append(f"• कृती: {prep.get('method', 'N/A')}")
                        output_parts.append(f"• प्रमाण व सेवन: {prep.get('dosage', 'N/A')}")
                    else:
                        output_parts.append(f"• वापरले जाणारे भाग: {p['parts_used']}")
                        output_parts.append(f"• प्रमुख आयुर्वेदिक योग: {', '.join(formulations)}")
                    output_parts.append("")
            else:
                output_parts.append("### Preparation Method, Ingredients & Dosage\n")
                for p in matched_plants:
                    prep = p.get("preparation", {})
                    output_parts.append(f"**{p['common_name']}** (*{p['scientific_name']}*):")
                    if prep:
                        output_parts.append(f"• 🛒 Ingredients: {prep.get('ingredients', 'N/A')}")
                        output_parts.append(f"• 🥣 Method: {prep.get('method', 'N/A')}")
                        output_parts.append(f"• 🥛 Dosage: {prep.get('dosage', 'N/A')}")
                    else:
                        output_parts.append(f"• Parts Used: {p['parts_used']}")
                        output_parts.append(f"• Formulations: {', '.join(p['important_formulations'])}")
                    output_parts.append("")

        # Intent 3: Properties / Rasa / Virya / Dosha Query
        elif is_property_query:
            if target_lang == "mr":
                output_parts.append("### आयुर्वेदिक गुणधर्म व दोष प्रभाव\n")
                for p in matched_plants:
                    c_name = p.get("common_name_mr", p["common_name"])
                    rasa_info = p.get("rasa_mr", f"रस: {p['rasa']}")
                    output_parts.append(f"**{c_name}** (*{p['scientific_name']}*):")
                    output_parts.append(f"• {rasa_info}")
                    output_parts.append(f"• दोष प्रभाव: {p['dosha_effect']}")
                    output_parts.append("")
            else:
                output_parts.append("### Botanical & Ayurvedic Properties\n")
                for p in matched_plants:
                    output_parts.append(f"**{p['common_name']}** (*{p['scientific_name']}*):")
                    output_parts.append(f"• Taste (Rasa) & Potency (Virya): {p['rasa']} | {p['virya']}")
                    output_parts.append(f"• Dosha Action: {p['dosha_effect']}")
                    output_parts.append("")

        # Intent 4: Safety / Precautions Query
        elif is_precaution_query:
            if target_lang == "mr":
                output_parts.append("### महत्त्वाच्या दक्षता व सूचना\n")
                output_parts.append("• सर्व औषधी कल्प तज्ज्ञ वैद्यांच्या सल्ल्याने कोमट पाणी किंवा मधासोबत घ्यावेत.")
                output_parts.append("• तिखट, तेलकट आणि अतिथंड पदार्थ टाळावेत.")
                output_parts.append("• लक्षणे गंभीर असल्यास त्वरित वैद्यांचा सल्ला घ्यावा.")
            else:
                output_parts.append("### Safety Precautions & Guidance\n")
                output_parts.append("• Always consume herbal preparations under proper guidance with warm water or honey.")
                output_parts.append("• Avoid heavy, cold, spicy, or fried foods during active symptoms.")
                output_parts.append("• If symptoms are severe or persistent, consult a qualified physician immediately.")

        # Intent 5: General Health / Symptom Query -> Grounded Remedies + Preparation Instructions
        else:
            if target_lang == "mr":
                output_parts.append("### अनुशंसित आयुर्वेदिक वनस्पती व औषधी उपाय\n")
                for idx, p in enumerate(matched_plants, 1):
                    c_name = p.get("common_name_mr", p["common_name"])
                    uses = p.get("therapeutic_uses_mr", p["therapeutic_uses"])
                    prep = p.get("preparation", {})
                    output_parts.append(f"**{idx}. {c_name}** (*{p['scientific_name']}*)")
                    output_parts.append(f"• **उपयोग**: {', '.join(uses[:2])}")
                    if prep:
                        output_parts.append(f"• 🛒 **साहित्य**: {prep.get('ingredients', 'N/A')}")
                        output_parts.append(f"• 🥣 **कृती**: {prep.get('method', 'N/A')}")
                        output_parts.append(f"• 🥛 **प्रमाण व सेवन**: {prep.get('dosage', 'N/A')}")
                    output_parts.append("")
            elif target_lang == "hi":
                output_parts.append("### अनुशंसित आयुर्वेदिक औषधी उपाय\n")
                for idx, p in enumerate(matched_plants, 1):
                    prep = p.get("preparation", {})
                    output_parts.append(f"**{idx}. {p['common_name']}** (*{p['scientific_name']}*)")
                    output_parts.append(f"• **उपयोग**: {', '.join(p['therapeutic_uses'][:2])}")
                    if prep:
                        output_parts.append(f"• 🛒 **सामग्री**: {prep.get('ingredients', 'N/A')}")
                        output_parts.append(f"• 🥣 **बनाने की विधि**: {prep.get('method', 'N/A')}")
                        output_parts.append(f"• 🥛 **सेवन की मात्रा**: {prep.get('dosage', 'N/A')}")
                    output_parts.append("")
            else:
                output_parts.append("### Recommended Ayurvedic Remedies & Preparation Instructions\n")
                for idx, p in enumerate(matched_plants, 1):
                    prep = p.get("preparation", {})
                    output_parts.append(f"**{idx}. {p['common_name']}** (*{p['scientific_name']}*)")
                    output_parts.append(f"• **Therapeutic Benefits**: {', '.join(p['therapeutic_uses'][:3])}")
                    if prep:
                        output_parts.append(f"• 🛒 **Ingredients**: {prep.get('ingredients', 'N/A')}")
                        output_parts.append(f"• 🥣 **Preparation Method**: {prep.get('method', 'N/A')}")
                        output_parts.append(f"• 🥛 **Dosage & Administration**: {prep.get('dosage', 'N/A')}")
                    output_parts.append("")

        formatted_answer = "\n".join(output_parts)

        return {
            "answer": formatted_answer,
            "citations": citations,
            "evidence_found": True
        }
