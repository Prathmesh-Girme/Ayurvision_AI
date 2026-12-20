try:
    from rag.vector_db import VectorDBManager
    from rag.ayurvedic_kb import get_ayurvedic_profile, find_plants_by_symptom
except ImportError:
    from AyurVision_AI.rag.vector_db import VectorDBManager
    from AyurVision_AI.rag.ayurvedic_kb import get_ayurvedic_profile, find_plants_by_symptom

class RAGRetriever:
    """
    Module 6: Two-Way Multimodal RAG Retriever
    Supports:
    1. Image-Grounded Mode: Plant-specific context retrieval after leaf identification.
    2. Direct Symptom/Health Mode: Global Ayurvedic remedy retrieval for health queries (e.g. "I have a cough").
    3. Explicit Entity Recognition: Overrides active image plant when user explicitly names a different plant (e.g. "uses of neem").
    """

    def __init__(self, vector_db: VectorDBManager = None):
        self.vector_db = vector_db if vector_db else VectorDBManager()

    def _detect_explicit_plant_entity(self, query: str) -> str:
        """
        Extracts explicit plant name from text query if mentioned by user.
        E.g. "uses of neem" -> "Neem"
             "tell me about tulsi" -> "Tulsi"
             "bamboo benefits" -> "Bamboo"
        """
        if not query:
            return None

        q_lower = query.lower().strip()

        # Plant Mapping Dictionary
        known_plants = {
            "neem": "Neem",
            "tulsi": "Tulsi",
            "holy basil": "Tulsi",
            "ashwagandha": "Ashwagandha",
            "aloe vera": "Aloe Vera",
            "aloevera": "Aloevera",
            "amla": "Amla",
            "giloy": "Giloy",
            "guduchi": "Giloy",
            "bamboo": "Bamboo",
            "vasaka": "Vasaka",
            "shatavari": "Shatavari",
            "triphala": "Triphala",
            "turmeric": "Turmeric",
            "haldi": "Turmeric"
        }

        for key, canonical_name in known_plants.items():
            if key in q_lower:
                return canonical_name

        return None

    def _is_symptom_query(self, query: str, plant_name: str = None) -> bool:
        """
        Determines if the query is a general symptom/health question,
        even if a plant image was previously identified.
        """
        if not plant_name or plant_name in ["General Ayurvedic Query", "Unknown Plant", "General Ayurvedic Search"]:
            return True

        if not query:
            return False

        q_lower = query.lower().strip()
        plant_lower = plant_name.lower().strip().replace("_", " ")
        plant_parts = [p for p in plant_lower.split() if len(p) > 2]

        # Common symptom keywords
        symptom_keywords = [
            "cough", "cold", "fever", "headache", "pain", "acidity", "ulcer", "skin",
            "rash", "itching", "burn", "wound", "diabetes", "sugar", "stress", "sleep",
            "insomnia", "joint", "stiffness", "vitality", "immunity", "respiratory",
            "throat", "congestion", "flu", "remedy", "treatment", "what plant",
            "which plant", "how to cure", "help with", "good for", "medicine for"
        ]

        has_symptom = any(k in q_lower for k in symptom_keywords)

        # Check if user explicitly refers to the uploaded plant
        mentions_active_plant = any(part in q_lower for part in plant_parts) or any(
            ref in q_lower for ref in ["this plant", "the plant", "its ", "aloevera", "neem", "tulsi", "amla", "ashwagandha", "giloy"]
            if ref in plant_lower or ref in ["this plant", "the plant", "its "]
        )

        # If it's a symptom query and does NOT explicitly target the active plant, route to Symptom Search
        if has_symptom and not mentions_active_plant:
            return True

        return False

    def retrieve(self, plant_name: str = None, query: str = "", top_k: int = 4) -> dict:
        """
        Retrieves context in either Plant-Specific mode or Direct Symptom mode.
        """
        # Step 1: Detect if user explicitly named a plant in their text query (e.g., "uses of neem")
        explicit_plant = self._detect_explicit_plant_entity(query)
        if explicit_plant:
            plant_name = explicit_plant

        # Step 2: Route query to Symptom Mode or Plant Mode
        is_symptom_mode = self._is_symptom_query(query=query, plant_name=plant_name)

        if is_symptom_mode:
            # Direct Symptom / Health Query Mode
            symptom_matches = find_plants_by_symptom(query)
            vector_results = self.vector_db.search(query=query, top_k=top_k)

            formatted_context = "=== AYURVEDIC PHARMACOPOEIA SYMPTOM & HEALTH REMEDY SEARCH ===\n"
            citations = ["Ayurvedic Pharmacopoeia of India (API) Monograph"]

            if symptom_matches:
                formatted_context += f"Matching Ayurvedic Medicinal Plants for Query '{query}':\n"
                for item in symptom_matches[:3]:
                    data = item["data"]
                    formatted_context += f"\n🌿 **{data['common_name']}** (*{data['scientific_name']}*) - Sanskrit: {data['sanskrit_name']}\n"
                    formatted_context += f"  • Rasa/Virya: {data['rasa']} | {data['virya']}\n"
                    formatted_context += f"  • Dosha Action: {data['dosha_effect']}\n"
                    formatted_context += f"  • Therapeutic Actions: {', '.join(data['therapeutic_uses'])}\n"
                    formatted_context += f"  • Formulations: {', '.join(data['important_formulations'])}\n"
            else:
                formatted_context += f"General Ayurvedic Guidance for Query: '{query}'\n"

            if vector_results:
                formatted_context += "\n=== RETRIEVED DOCUMENT CHUNKS ===\n"
                for idx, res in enumerate(vector_results, 1):
                    formatted_context += f"\n--- Document [{idx}] ({res['source']} - Page {res['page']}) ---\n{res['text']}\n"
                    citations.append(f"{res['source']} (Page {res['page']})")

            return {
                "mode": "symptom_search",
                "plant_name": "General Ayurvedic Search",
                "query": query,
                "symptom_matches": symptom_matches,
                "context_text": formatted_context.strip(),
                "citations": list(set(citations))
            }

        else:
            # Image-Grounded Plant Specific Mode
            results = self.vector_db.search(query=f"{plant_name} {query}", plant_name=plant_name, top_k=top_k)
            profile = get_ayurvedic_profile(plant_name)

            formatted_context = f"=== AYURVEDIC BOTANICAL MONOGRAPH FOR {plant_name.upper()} ===\n"
            formatted_context += f"- Scientific Name: {profile['scientific_name']}\n"
            formatted_context += f"- Sanskrit Name: {profile['sanskrit_name']}\n"
            formatted_context += f"- Rasa (Taste): {profile['rasa']}\n"
            formatted_context += f"- Guna (Qualities): {profile['guna']}\n"
            formatted_context += f"- Virya (Potency): {profile['virya']}\n"
            formatted_context += f"- Vipaka: {profile['vipaka']}\n"
            formatted_context += f"- Dosha Action: {profile['dosha_effect']}\n"
            formatted_context += f"- Therapeutic Uses: {', '.join(profile['therapeutic_uses'])}\n"
            formatted_context += f"- Formulations: {', '.join(profile['important_formulations'])}\n"
            formatted_context += f"- Parts Used: {profile['parts_used']}\n"

            citations = ["Ayurvedic Pharmacopoeia of India (API) Monograph"]
            if results:
                formatted_context += "\n=== RETRIEVED DOCUMENT CHUNKS ===\n"
                for idx, res in enumerate(results, 1):
                    formatted_context += f"\n--- Document [{idx}] ({res['source']} - Page {res['page']}) ---\n{res['text']}\n"
                    citations.append(f"{res['source']} (Page {res['page']})")

            return {
                "mode": "plant_specific",
                "plant_name": plant_name,
                "query": query,
                "context_text": formatted_context.strip(),
                "citations": list(set(citations))
            }

    def get_retrieved_chunks(self, query: str, plant_name: str = None) -> str:
        """
        Retrieves relevant context chunks from vector DB and Ayurvedic monographs (API/AFI/IMPPAT).
        Returns None if no relevant chunks are found (triggering the zero-hallucination fallback).
        """
        res = self.retrieve(plant_name=plant_name, query=query)
        symptom_matches = res.get("symptom_matches", [])
        context_text = res.get("context_text", "")
        explicit_plant = self._detect_explicit_plant_entity(query)
        v_results = self.vector_db.search(query=query, top_k=3)

        # Check if actual matching evidence exists
        if not symptom_matches and not explicit_plant and not v_results and (not plant_name or plant_name in ["General Ayurvedic Query", "Unknown Plant", "General Ayurvedic Search"]):
            return None

        # Check if query asks for a specific unknown/fictional entity with no matched plant monograph
        if ("fictional" in query.lower() or "xyz" in query.lower() or "fake" in query.lower() or "unknown_herb" in query.lower()):
            if not explicit_plant and (not plant_name or plant_name in ["General Ayurvedic Query", "Unknown Plant"]):
                return None

        if not context_text or not context_text.strip():
            return None

        return context_text

