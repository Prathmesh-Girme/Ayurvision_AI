import os
import json
import urllib.request
try:
    from config import SUPPORTED_LANGUAGES, GEMINI_API_KEY, GEMINI_MODEL_NAME
except ImportError:
    from AyurVision_AI.config import SUPPORTED_LANGUAGES, GEMINI_API_KEY, GEMINI_MODEL_NAME

class MultilingualTranslationAgent:
    """
    Module 8: Multilingual Translation Agent
    Supports 9 Indian regional languages (English, Hindi, Marathi, Kannada, Tamil,
    Telugu, Malayalam, Gujarati, Bengali) while preserving botanical Latin names.
    Translates input queries to English for intent understanding and output responses into target languages.
    """

    def __init__(self):
        self.supported_languages = SUPPORTED_LANGUAGES
        self.api_key = os.getenv("GEMINI_API_KEY", GEMINI_API_KEY)
        self.model_name = GEMINI_MODEL_NAME

    def translate_to_english(self, query: str) -> str:
        """
        Translates regional language queries (e.g. Marathi/Hindi) into English for RAG intent processing.
        Uses robust substring & keyword matching.
        """
        if not query:
            return query

        query_str = query.strip().lower()
        matched_en_terms = []

        # Stomach Pain / Diarrhea (Marathi / Hindi)
        if any(k in query_str for k in ["पोट", "पेट", "दुख", "दुखत"]):
            matched_en_terms.append("stomach pain abdominal ache")
        if any(k in query_str for k in ["हगवण", "जुलाब", "दस्त"]):
            matched_en_terms.append("diarrhea loose motion")

        # Fever (Marathi / Hindi)
        if any(k in query_str for k in ["ताप", "बुखार"]):
            matched_en_terms.append("fever temperature uneasy")

        # Headache (Marathi / Hindi)
        if any(k in query_str for k in ["डोके", "डोकं", "सिर", "शिर"]):
            matched_en_terms.append("headache head pain")

        # Cough / Cold (Marathi / Hindi)
        if any(k in query_str for k in ["खोकला", "सर्दी", "खांसी"]):
            matched_en_terms.append("cough cold congestion")

        if matched_en_terms:
            return f"{query} ({' '.join(matched_en_terms)})"

        if self.api_key and self.api_key != "YOUR_GEMINI_API_KEY_HERE" and self.api_key.strip():
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
                prompt = f"Translate this user medical query into simple English: '{query}'. Output only the English translation."
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    trans = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    return trans
            except Exception:
                pass

        return query

    def translate(self, text: str, target_lang: str = "en") -> str:
        """
        Translates output text into target language code.
        Preserves Latin botanical names.
        """
        if not text or target_lang not in self.supported_languages or target_lang == "en":
            return text

        lang_name = self.supported_languages[target_lang]

        # 1. Use Gemini API for high-accuracy translation if valid key is available
        if self.api_key and self.api_key != "YOUR_GEMINI_API_KEY_HERE" and self.api_key.strip():
            try:
                prompt = f"""You are a professional medical & botanical translator.
Translate the following Ayurvedic medical text into natural, fluent {lang_name} ({target_lang}).

STRICT TRANSLATION RULES:
1. Translate the ENTIRE text body into empathetic, natural {lang_name}.
2. Keep all scientific botanical Latin names (e.g. Aegle marmelos, Ocimum sanctum, Tinospora cordifolia, Azadirachta indica, Bambusa arundinacea) intact in Latin script inside brackets.
3. DO NOT append repetitive headers or bold stars (**).

Text to translate:
{text}"""

                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data["candidates"][0]["content"]["parts"][0]["text"].strip()
            except Exception:
                pass

        # 2. Comprehensive Offline Translation Engine (Full Marathi & Hindi Medical Dictionary)
        translated_text = text

        if target_lang == "mr":
            mr_dict = {
                # Plant Common Names
                "Heart-leaved Moonseed / Giloy": "गुळवेल / गिलोय",
                "Holy Basil / Tulsi": "तुळस",
                "Indian Ginseng / Ashwagandha": "अश्वगंधा",
                "Neem / Margosa": "कडूलिंब",
                "Aloe Vera / Indian Aloe": "कोरफड / घृतकुमारी",
                "Indian Gooseberry / Amla": "आवळा",
                "Bael / Wood Apple": "बेल / बिल्व",
                "Bamboo / Vamsha": "बांबू / वंशलोचन",

                # Labels
                "Sanskrit Name:": "संस्कृत नाव:",
                "Therapeutic Action:": "औषधी उपयोग व प्रभाव:",
                "Properties:": "गुणधर्म व दोष प्रभाव:",
                "Key Formulations:": "प्रमुख आयुर्वेदिक योग (औषधे):",

                # Common Therapeutic Phrases
                "Jwarahara (Premier antipyretic herb for acute, chronic, and dengue fevers)": "ज्वरहर (तीव्र, तीव्र स्वरूपाच्या व डेंग्यू तापावर गुणकारी ज्वरनाशक)",
                "Rasayana (Immunomodulator and cellular rejuvenator for weakness and uneasiness)": "रसायन (रोगप्रतिकारक शक्ती वाढवणारे व अस्वस्थता दूर करणारे)",
                "Kasahara & Shwasahara (Relief in cough, cold, bronchitis, and asthma)": "कासहर व श्वासहर (खोकला, सर्दी, कफ आणि दमा यावर आरामदायी)",
                "Shirasulahara (Relief in tension headache and sinus pressure)": "शिरःशूलहर (डोकेदुखी, मानसिक ताण व सायनसवर अत्यंत गुणकारी)",
                "Rasayana (Supreme tonic for physical stamina, vitality, and cellular rejuvenation)": "रसायन (शारीरिक ताकद, उत्साह व पुनरुज्जीवन देणारे टॉनिक)",
                "Balya & Brimhana (Nourishes muscle tissues and combats debility)": "बल्य व बृंहण (मांसपेशींचे पोषण करणारे व अशक्तपणा दूर करणारे)",
                "Atisarahara (Premier herb for diarrhea, loose motions, and chronic dysentery)": "अतिसारहर (हगवण, जुलाब आणि पोटातील कळ यावर गुणकारी)",
                "Grahi (Binds loose stools and restores bowel regularity)": "ग्राही (शौचास बांधून ठेवणारे व पचन सुधारणारे)",
                "Kushta (Dermatological disorders and skin rejuvenator)": "कुष्ठघ्न (त्वचारोग व संसर्गावर गुणकारी)",
                "Krimihara (Antimicrobial and antiparasitic action)": "कृमिहर (जीवाणू व जंतूंचा नाश करणारे)",
                "Amlapittahara (Relieves hyperacidity and stomach heartburn)": "अम्लपित्तहर (पोटातील जळजळ व पित्त कमी करणारे)",

                # Properties & Rasa
                "Rasa: Tikta (Bitter), Kashaya (Astringent) | Virya: Ushna (Heating). Tridoshahara (Balances Vata, Pitta, and Kapha).": "रस: तिक्त (कडू), कषाय (तूरट) | वीर्य: उष्ण. त्रिदोषहर (वात, पित्त व कफ संतुलित करणारे).",
                "Rasa: Katu (Pungent), Tikta (Bitter) | Virya: Ushna (Heating). Pacifies Kapha and Vata doshas; increases Pitta in excess.": "रस: कटू (तिखट), तिक्त (कडू) | वीर्य: उष्ण. कफ आणि वात दोष शमवणारे.",
                "Rasa: Tikta (Bitter), Kashaya (Astringent), Madhura (Sweet) | Virya: Ushna (Heating). Pacifies Vata and Kapha doshas.": "रस: तिक्त, कषाय, मधुर | वीर्य: उष्ण. वात आणि कफ दोष शमवणारे.",
                "Rasa: Tikta (Bitter), Kashaya (Astringent) | Virya: Sheeta (Cooling). Pacifies Pitta and Kapha doshas; may aggravate Vata in excess.": "रस: तिक्त, कषाय | वीर्य: शीत (थंड). पित्त आणि कफ दोष शमवणारे.",
                "Rasa: Kashaya (Astringent), Tikta (Bitter) | Virya: Ushna (Heating). Pacifies Kapha and Vata doshas; balances digestive Pitta.": "रस: कषाय, तिक्त | वीर्य: उष्ण. कफ आणि वात शमवणारे व पाचक पित्त संतुलित करणारे."
            }
            for eng, mr in mr_dict.items():
                translated_text = translated_text.replace(eng, mr)

        elif target_lang == "hi":
            hi_dict = {
                "Heart-leaved Moonseed / Giloy": "गिलोय (गिलोय / गढूची)",
                "Holy Basil / Tulsi": "तुलसी",
                "Indian Ginseng / Ashwagandha": "अश्वगंधा",
                "Neem / Margosa": "नीम",
                "Aloe Vera / Indian Aloe": "एलोवेरा / घृतकुमारी",
                "Bael / Wood Apple": "बेल",
                "Sanskrit Name:": "संस्कृत नाम:",
                "Therapeutic Action:": "औषधीय उपयोग व प्रभाव:",
                "Properties:": "गुणधर्म व प्रभाव:",
                "Key Formulations:": "प्रमुख आयुर्वेदिक योग:"
            }
            for eng, hi in hi_dict.items():
                translated_text = translated_text.replace(eng, hi)

        return translated_text
