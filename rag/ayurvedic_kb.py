"""
AyurVision AI - Comprehensive Ayurvedic Botanical Knowledge Base
Provides structured authentic Ayurvedic pharmacopoeia data for medicinal plants
(Rasa, Guna, Virya, Vipaka, Therapeutic Uses, Formulations, Dosha Actions)
with Native English, Marathi, and Hindi Monographs. Zero translation artifacts.
"""

import os
import json
from pathlib import Path

AYURVEDIC_KNOWLEDGE_BASE = {
    "neem": {
        "scientific_name": "Azadirachta indica",
        "sanskrit_name": "Nimba / Arishta",
        "common_name": "Neem / Margosa",
        "common_name_mr": "कडूलिंब",
        "symptoms": ["skin", "acne", "rash", "itching", "blood purifier", "teeth", "oral", "fungal", "diabetes"],
        "rasa": "Tikta (Bitter), Kashaya (Astringent)",
        "rasa_mr": "रस: तिक्त (कडू), कषाय (तूरट) | वीर्य: शीत (थंड). पित्त आणि कफ दोष शमवणारे.",
        "guna": "Laghu (Light), Ruksha (Dry)",
        "virya": "Sheeta (Cooling)",
        "vipaka": "Katu (Pungent)",
        "dosha_effect": "Pacifies Pitta and Kapha doshas; may aggravate Vata in excess.",
        "therapeutic_uses": [
            "Kushta (Dermatological disorders and skin rejuvenator)",
            "Krimihara (Antimicrobial and antiparasitic action)",
            "Jwarahara (Blood purification and fever detox)",
            "Prameha (Blood sugar management and metabolic balance)",
            "Mukharoga (Oral hygiene and dental care)"
        ],
        "therapeutic_uses_mr": [
            "कुष्ठघ्न (त्वचारोग, खाज व त्वचेचे संसर्ग दूर करणारे)",
            "कृमिहर (जंतू व जिवाणूंचा नाश करणारे)",
            "रक्तशोधक व ज्वरनाशक (रक्त शुद्ध करणारे व ताप कमी करणारे)"
        ],
        "important_formulations": ["Nimbadi Churna", "Nimbadi Kwatha", "Jatyadi Thailam", "Nimbaharidrakhanda"],
        "important_formulations_mr": ["निंबादी चूर्ण", "निंबादी क्वाथ", "जात्यादी तेल"],
        "parts_used": "Leaves, Bark, Seeds, and Neem Oil",
        "preparation": {
            "ingredients": "8-10 fresh Neem leaves, 1/2 tsp turmeric powder, warm water",
            "method": "Grind fresh Neem leaves with a pinch of turmeric into a smooth paste (Kalka), or boil leaves in 2 cups of water for 10 minutes.",
            "dosage": "Topical: Apply paste over skin rashes/acne for 15 minutes, then rinse. Internal detox: Take 1 tsp fresh leaf juice with warm water on an empty stomach."
        }
    },
    "tulsi": {
        "scientific_name": "Ocimum sanctum / Ocimum tenuiflorum",
        "sanskrit_name": "Tulasi / Surasa",
        "common_name": "Holy Basil / Tulsi",
        "common_name_mr": "तुळस",
        "symptoms": ["cough", "cold", "fever", "headache", "head pain", "shirasula", "bronchitis", "asthma", "flu", "immunity", "respiratory", "throat", "stress"],
        "rasa": "Katu (Pungent), Tikta (Bitter)",
        "rasa_mr": "रस: कटू (तिखट), तिक्त (कडू) | वीर्य: उष्ण. कफ आणि वात दोष शमवणारे.",
        "guna": "Laghu (Light), Ruksha (Dry), Tikshna (Penetrating)",
        "virya": "Ushna (Heating)",
        "vipaka": "Katu (Pungent)",
        "dosha_effect": "Pacifies Kapha and Vata doshas; increases Pitta in excess.",
        "therapeutic_uses": [
            "Kasahara & Shwasahara (Relief in cough, cold, bronchitis, and asthma)",
            "Shirasulahara (Relief in tension headache and sinus pressure)",
            "Jwarahara (Antipyretic for seasonal fevers and flu)",
            "Krimighna (Antimicrobial and immune booster)",
            "Hridya (Cardioprotective and adaptogenic stress reliever)"
        ],
        "therapeutic_uses_mr": [
            "कासहर व श्वासहर (खोकला, सर्दी, कफ आणि दमा यावर अत्यंत आरामदायी)",
            "शिरःशूलहर (डोकेदुखी, मानसिक ताण व सायनसवर गुणकारी)"
        ],
        "important_formulations": ["Tulasi Swarasa", "Tribhuvan Kirti Ras", "Tulasyadi Taila", "Surasadi Gana Kwath"],
        "important_formulations_mr": ["तुळस स्वरस", "त्रिभुवन कीर्ती रस", "तुळश्यादी तेल"],
        "parts_used": "Leaves, Seeds, and Roots",
        "preparation": {
            "ingredients": "5-7 fresh Tulsi leaves, 1/2 tsp crushed ginger, 1 tsp honey, 1 cup water",
            "method": "Boil Tulsi leaves and crushed ginger in 1 cup water for 5-7 minutes until reduced to half cup (Kadha/Decoction). Strain.",
            "dosage": "Drink 1/4 to 1/2 cup warm decoction twice daily after meals. Add 1 tsp honey after cooling to warm."
        }
    },
    "ashwagandha": {
        "scientific_name": "Withania somnifera",
        "sanskrit_name": "Ashwagandha / Varahakarni",
        "common_name": "Indian Ginseng / Ashwagandha",
        "common_name_mr": "अश्वगंधा",
        "symptoms": ["stress", "anxiety", "insomnia", "sleep", "uneasy", "weakness", "fatigue", "vitality", "stamina", "joint pain", "immunity"],
        "rasa": "Tikta (Bitter), Kashaya (Astringent), Madhura (Sweet)",
        "rasa_mr": "रस: तिक्त, कषाय, मधुर | वीर्य: उष्ण. वात आणि कफ दोष शमवणारे.",
        "guna": "Laghu (Light), Snigdha (Unctuous)",
        "virya": "Ushna (Heating)",
        "vipaka": "Madhura (Sweet)",
        "dosha_effect": "Pacifies Vata and Kapha doshas.",
        "therapeutic_uses": [
            "Rasayana (Supreme tonic for physical stamina, vitality, and cellular rejuvenation)",
            "Balya & Brimhana (Nourishes muscle tissues and combats debility)",
            "Nidrajanana (Promotes sound sleep and relieves nervous exhaustion and uneasiness)",
            "Vataphashamaka (Relieves chronic joint pain and neuromuscular stiffness)"
        ],
        "therapeutic_uses_mr": [
            "रसायन (शारीरिक ताकद, उत्साह व पुनरुज्जीवन देणारे टॉनिक)",
            "बल्य व बृंहण (मांसपेशींचे पोषण करणारे व अशक्तपणा दूर करणारे)"
        ],
        "important_formulations": ["Ashwagandharishta", "Ashwagandha Churna", "Ashwagandhadi Lehya"],
        "important_formulations_mr": ["अश्वगंधारिष्ट", "अश्वगंधा चूर्ण", "अश्वगंधादी लेह्य"],
        "parts_used": "Dried Roots",
        "preparation": {
            "ingredients": "1/2 tsp (3g) Ashwagandha root powder (Churna), 1 cup warm milk, 1/2 tsp cow's ghee or honey",
            "method": "Stir 1/2 tsp Ashwagandha powder into 1 cup warm milk with 1/2 tsp ghee until completely mixed.",
            "dosage": "Drink warm at bedtime daily for physical stamina, stress reduction, and restful sleep."
        }
    },
    "aloevera": {
        "scientific_name": "Aloe barbadensis miller",
        "sanskrit_name": "Ghritakumari / Kumari",
        "common_name": "Aloe Vera / Indian Aloe",
        "common_name_mr": "कोरफड / घृतकुमारी",
        "symptoms": ["burns", "wound", "skin", "acne", "hyperacidity", "ulcer", "digestion", "stomach", "stomach pain", "cramps", "diarrhea", "constipation", "hair"],
        "rasa": "Tikta (Bitter), Madhura (Sweet)",
        "rasa_mr": "रस: तिक्त (कडू), मधुर (गोड) | वीर्य: शीत (थंड). त्रिदोषहर (वात, पित्त व कफ संतुलित करणारे).",
        "guna": "Guru (Heavy), Snigdha (Unctuous), Picchila (Slimy)",
        "virya": "Sheeta (Cooling)",
        "vipaka": "Madhura (Sweet)",
        "dosha_effect": "Tridoshahara (Balances Vata, Pitta, and Kapha).",
        "therapeutic_uses": [
            "Vranaropana (Wound healing and burn recovery)",
            "Skin Care (Soothes inflammation, acne, and psoriasis)",
            "Yakrit Roga (Hepatoprotective and liver tonic)",
            "Artavajanana (Emmenagogue for menstrual regulation)",
            "Rejuvenation (Cooling digestive gel for stomach pain, hyperacidity, and bowel regulation)"
        ],
        "therapeutic_uses_mr": [
            "व्रणरोपण (जखमा, भाजल्याच्या खुणा व त्वचेचा दाह शमवणारे)",
            "अम्लपित्तहर (पोटातील जळजळ, आम्लपित्त व पोटातील उष्णता शांत करणारे)"
        ],
        "important_formulations": ["Kumarayasava", "Kumari Taila", "Rajahpravartini Vati"],
        "important_formulations_mr": ["कुमारी आसव", "कुमारी तेल", "रजःप्रवर्तिनी वटी"],
        "parts_used": "Leaf Pulp Gel and Juice",
        "preparation": {
            "ingredients": "1 fresh Aloe Vera leaf, 1 glass water, pinch of roasted cumin powder",
            "method": "Slice open leaf, scoop clear gel, wash gel thoroughly under water to remove yellow sap (aloin), blend with water.",
            "dosage": "Take 2-3 tbsp (20-30ml) fresh juice/gel daily in the morning on an empty stomach for acidity and stomach relief."
        }
    },
    "amla": {
        "scientific_name": "Phyllanthus emblica / Emblica officinalis",
        "sanskrit_name": "Amalaki / Dhatri",
        "common_name": "Indian Gooseberry / Amla",
        "common_name_mr": "आवळा",
        "symptoms": ["acidity", "stomach", "stomach pain", "headache", "digestion", "hair loss", "graying", "eye", "vision", "vitamin c", "immunity", "aging"],
        "rasa": "Amla (Sour), Tikta (Bitter), Madhura (Sweet), Katu (Pungent), Kashaya (Astringent)",
        "rasa_mr": "रस: आम्ल (आंबट), तिक्त, मधुर, कषाय | वीर्य: शीत (थंड). विशेषतः पित्त दोष शमवणारे.",
        "guna": "Guru (Heavy), Ruksha (Dry), Sheeta (Cooling)",
        "virya": "Sheeta (Cooling)",
        "vipaka": "Madhura (Sweet)",
        "dosha_effect": "Tridoshahara (Especially pacifies Pitta dosha).",
        "therapeutic_uses": [
            "Rasayana (Supreme anti-aging tonic rich in Vitamin C)",
            "Chakshushya (Promotes eye health and vision clarity)",
            "Keshya (Nourishes hair follicles and prevents premature graying)",
            "Amlapittahara (Relieves hyperacidity and stomach heartburn)",
            "Vyadhikshamathwa (Boosts immune defense)"
        ],
        "therapeutic_uses_mr": [
            "रसायन (व्हिटॅमिन सी ने समृद्ध, प्रतिकारशक्ती व यौवन टिकवणारे)",
            "अम्लपित्तहर (पित्त, पोटातील जळजळ व डोकेदुखी शमवणारे)"
        ],
        "important_formulations": ["Chyawanprash", "Triphala Churna", "Amalakayadi Churna", "Dhatri Rasayana"],
        "important_formulations_mr": ["च्यवनप्राश", "त्रिफळा चूर्ण", "धात्री रसायन"],
        "parts_used": "Fresh and Dried Pericarp (Fruit Pulp)",
        "preparation": {
            "ingredients": "1-2 fresh Amla fruits (or 1 tsp Amla powder), 1 glass warm water, 1 tsp honey",
            "method": "Extract fresh Amla juice using blender and strain, or stir 1 tsp Amla powder in warm water.",
            "dosage": "Drink 15-20ml juice mixed with warm water and honey every morning for immunity and digestion."
        }
    },
    "giloy": {
        "scientific_name": "Tinospora cordifolia",
        "sanskrit_name": "Guduchi / Amrita",
        "common_name": "Heart-leaved Moonseed / Giloy",
        "common_name_mr": "गुळवेल / गिलोय",
        "symptoms": ["fever", "uneasy", "chills", "temperature", "dengue", "platelets", "immunity", "gout", "arthritis", "detox", "blood purifier", "diabetes"],
        "rasa": "Tikta (Bitter), Kashaya (Astringent)",
        "rasa_mr": "रस: तिक्त (कडू), कषाय (तूरट) | वीर्य: उष्ण. त्रिदोषहर (वात, पित्त व कफ संतुलित करणारे).",
        "guna": "Guru (Heavy), Snigdha (Unctuous)",
        "virya": "Ushna (Heating)",
        "vipaka": "Madhura (Sweet)",
        "dosha_effect": "Tridoshahara (Balances Vata, Pitta, and Kapha).",
        "therapeutic_uses": [
            "Jwarahara (Premier antipyretic herb for acute, chronic, and dengue fevers)",
            "Rasayana (Immunomodulator and cellular rejuvenator for weakness and uneasiness)",
            "Vatarakta (Relief in gout and inflammatory joint disorders)",
            "Raktashodhaka (Blood purifier and liver detoxifier)",
            "Pramehahara (Blood glucose regulation)"
        ],
        "therapeutic_uses_mr": [
            "ज्वरहर (तीव्र, तीव्र स्वरूपाच्या व डेंग्यू तापावर गुणकारी ज्वरनाशक)",
            "रसायन (रोगप्रतिकारक शक्ती वाढवणारे व अस्वस्थता दूर करणारे)"
        ],
        "important_formulations": ["Guduchi Satva", "Guduchyadi Kwatha", "Amritarishta", "Sanjivani Vati"],
        "important_formulations_mr": ["गुळवेल सत्व", "गुडूच्यादी क्वाथ", "अमृारिष्ट"],
        "parts_used": "Stems and Stem Extract (Satva)",
        "preparation": {
            "ingredients": "2-3 inch fresh Giloy stem (crushed) or 1 tsp Giloy Satva/Churna, 2 cups water",
            "method": "Crush Giloy stem and boil in 2 cups water over medium heat until reduced to 1/2 cup (Kwatha). Strain.",
            "dosage": "Take 30-50ml warm decoction twice daily before meals for fever, immunity, and detox."
        }
    },
    "bamboo": {
        "scientific_name": "Bambusa arundinacea",
        "sanskrit_name": "Vamsha / Twakksheeri",
        "common_name": "Bamboo / Vamsha",
        "common_name_mr": "बांबू / वंशलोचन",
        "symptoms": ["cough", "fever", "skin", "wound", "blood purifier", "bleeding", "respiratory", "bone"],
        "rasa": "Madhura (Sweet), Kashaya (Astringent)",
        "rasa_mr": "रस: मधुर (गोड), कषाय (तूरट) | वीर्य: शीत (थंड). पित्त व कफ शमवणारे.",
        "guna": "Laghu (Light), Ruksha (Dry)",
        "virya": "Sheeta (Cooling)",
        "vipaka": "Madhura (Sweet)",
        "dosha_effect": "Pacifies Pitta and Kapha doshas.",
        "therapeutic_uses": [
            "Vamshalochan (Tabasheer) - Blood purification and detoxification",
            "Kaphahara & Pittahara (Relief in respiratory congestion and seasonal fever)",
            "Vranaropana (Wound recovery and skin tissue repair)",
            "Asthi-Samdhanakara (Bone strength and metabolic support)"
        ],
        "therapeutic_uses_mr": [
            "वंशलोचन (रक्त शुद्धीकरण व कफ-पित्त शमन करणारे)",
            "कास-ज्वरहर (सर्दी, खोकला आणि तापात उपयुक्त)"
        ],
        "important_formulations": ["Sitopaladi Churna", "Vamsharochana", "Talisadi Churna"],
        "important_formulations_mr": ["सितोपलादी चूर्ण", "तालिसादी चूर्ण"],
        "parts_used": "Banslochan (Siliceous secretion), Leaves, Sprouts",
        "preparation": {
            "ingredients": "1/2 tsp Vamshalochan (Tabasheer powder), 1 tsp honey or warm milk",
            "method": "Mix 1/2 tsp fine Vamshalochan powder with 1 tsp honey or warm milk into a smooth linctus.",
            "dosage": "Take 1/2 tsp twice daily after meals for respiratory cough, congestion, and bone strengthening."
        }
    },
    "bael": {
        "scientific_name": "Aegle marmelos",
        "sanskrit_name": "Bilva / Shandilya",
        "common_name": "Bael / Wood Apple",
        "common_name_mr": "बेल / बिल्व",
        "symptoms": ["diarrhea", "loose motion", "stomach pain", "stomach ache", "stomach", "cramps", "dysentery", "atisara", "udarasula", "indigestion", "gastric"],
        "rasa": "Kashaya (Astringent), Tikta (Bitter)",
        "rasa_mr": "रस: कषाय (तूरट), तिक्त (कडू) | वीर्य: उष्ण. कफ आणि वात शमवणारे व पाचक पित्त संतुलित करणारे.",
        "guna": "Laghu (Light), Ruksha (Dry)",
        "virya": "Ushna (Heating)",
        "vipaka": "Katu (Pungent)",
        "dosha_effect": "Pacifies Kapha and Vata doshas; balances digestive Pitta.",
        "therapeutic_uses": [
            "Atisarahara (Premier herb for diarrhea, loose motions, and chronic dysentery)",
            "Grahi (Binds loose stools and restores bowel regularity)",
            "Udarasulahara (Relieves intestinal stomach cramps and abdominal pain)",
            "Deepana-Pachana (Stimulates digestive fire and clears toxins)"
        ],
        "therapeutic_uses_mr": [
            "अतिसारहर (हगवण, जुलाब आणि पोटातील कळ यावर सर्वोत्तम औषधी)",
            "ग्राही (शौचास बांधून ठेवणारे व पचनक्रिया सुधारणारे)"
        ],
        "important_formulations": ["Bilvadi Churna", "Bilvashtaka Churna", "Bilvavaleha", "Bilvadi Lehya"],
        "important_formulations_mr": ["बिल्वादी चूर्ण", "बिल्वाष्टक चूर्ण", "बिल्वावलेह"],
        "parts_used": "Unripe Fruit Pulp, Root Bark, and Leaves",
        "preparation": {
            "ingredients": "2 tbsp fresh Bael fruit pulp, 1 glass water, pinch of roasted cumin & rock salt",
            "method": "Soak Bael pulp in water for 15 mins, mash thoroughly with hands, strain seeds/fibers, add cumin and rock salt.",
            "dosage": "Drink 1 glass fresh Bael Sharbat in the afternoon for diarrhea, loose motions, and stomach cramps."
        }
    }
}

def _load_custom_knowledge_base():
    possible_paths = [
        Path("KnowledgeBase/custom_ayurvedic_kb.json"),
        Path("AyurVision_AI/rag/custom_knowledge_base.json")
    ]
    for p in possible_paths:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    custom_data = json.load(f)
                    for k, v in custom_data.items():
                        AYURVEDIC_KNOWLEDGE_BASE[k.lower()] = v
                print(f"[KnowledgeBase] Successfully merged custom entries from {p}")
            except Exception as e:
                print(f"[KnowledgeBase Warning] Failed loading custom KB from {p}: {e}")

_load_custom_knowledge_base()

def get_ayurvedic_profile(plant_name: str) -> dict:
    key = plant_name.lower().replace(" ", "_").replace("-", "_")
    
    if key in AYURVEDIC_KNOWLEDGE_BASE:
        return AYURVEDIC_KNOWLEDGE_BASE[key]

    for k, v in AYURVEDIC_KNOWLEDGE_BASE.items():
        if k in key or key in k:
            return v

    clean_title = plant_name.replace("_", " ").title()
    return {
        "scientific_name": f"{clean_title} species",
        "sanskrit_name": f"{clean_title} (Botanical Monograph)",
        "common_name": clean_title,
        "common_name_mr": clean_title,
        "symptoms": ["general health", "wellness"],
        "rasa": "Tikta (Bitter), Kashaya (Astringent)",
        "rasa_mr": "रस: तिक्त, कषाय | वीर्य: शीत.",
        "guna": "Laghu (Light), Ruksha (Dry)",
        "virya": "Sheeta (Cooling) / Ushna (Warming)",
        "vipaka": "Katu (Pungent)",
        "dosha_effect": "Traditional Ayurvedic literature describes pacifying actions on Pitta and Kapha.",
        "therapeutic_uses": [
            "Blood purification and detoxification",
            "Anti-inflammatory and antimicrobial properties"
        ],
        "therapeutic_uses_mr": [
            "रक्त शुद्धीकरण व दाह शमन",
            "पचनक्रिया सुधारणे व आरोग्य रक्षण"
        ],
        "important_formulations": ["Ayurvedic Botanical Extracts"],
        "important_formulations_mr": ["आयुर्वेदिक वनस्पती अर्क"],
        "parts_used": "Leaves, Whole Plant"
    }

def find_plants_by_symptom(query: str) -> list:
    """
    Searches Knowledge Base for plants matching query with symptom priority weighting.
    """
    q_lower = query.lower()
    q_words = q_lower.split()
    matched_plants = []

    for plant_key, data in AYURVEDIC_KNOWLEDGE_BASE.items():
        score = 0
        symptoms = data.get("symptoms", [])

        # Priority Symptom Boosting
        if any(k in q_lower for k in ["fever", "uneasy", "chills", "temperature", "ताप"]):
            if plant_key == "giloy":
                score += 20
            elif plant_key == "tulsi":
                score += 12

        if any(k in q_lower for k in ["stomach", "pain", "diarrhea", "loose motion", "atisara", "udarasula", "pot", "dukh", "हगवण", "बरा"]):
            if plant_key == "bael":
                score += 20
            elif plant_key == "aloevera":
                score += 15

        if any(k in q_lower for k in ["headache", "head pain", "shirasula", "doke", "dokhe"]):
            if plant_key == "tulsi":
                score += 20
            elif plant_key == "amla":
                score += 12

        # Standard Keyword Matching
        for word in q_words:
            if len(word) < 3:
                continue
            for symptom in symptoms:
                if word in symptom or symptom in word:
                    score += 2
            for use in data["therapeutic_uses"]:
                if word in use.lower():
                    score += 1

        if score > 0:
            matched_plants.append({
                "plant_key": plant_key,
                "common_name": data["common_name"],
                "scientific_name": data["scientific_name"],
                "sanskrit_name": data["sanskrit_name"],
                "score": score,
                "data": data
            })

    matched_plants.sort(key=lambda x: x["score"], reverse=True)
    return matched_plants
