import os
import json
import sys
import threading
import uuid
import types
import subprocess
import time
import urllib.request
from pathlib import Path

# Ensure OLLAMA_MODELS points to Drive D: and suppress Intel Fortran & HuggingFace warnings
os.environ["OLLAMA_MODELS"] = r"D:\ollama_models"
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def ensure_local_ollama_running():
    """
    Checks if local Ollama service is active on port 11434.
    If not, automatically launches Ollama server in background using D:\\ollama_models.
    """
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            if resp.status == 200:
                print("[AyurVision AI] Local Ollama server is active and running.")
                return
    except Exception:
        print("[AyurVision AI] Local Ollama server not detected. Auto-launching Ollama...")

    ollama_exe = os.path.expanduser(r"~\AppData\Local\Programs\Ollama\ollama.exe")
    if not os.path.exists(ollama_exe):
        ollama_exe = "ollama"

    try:
        env = os.environ.copy()
        env["OLLAMA_MODELS"] = r"D:\ollama_models"
        if sys.platform == "win32":
            DETACHED_PROCESS = 0x00000008
            subprocess.Popen([ollama_exe, "serve"], env=env, creationflags=DETACHED_PROCESS, close_fds=True)
        else:
            subprocess.Popen([ollama_exe, "serve"], env=env)
        
        for _ in range(10):
            time.sleep(0.5)
            try:
                req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
                with urllib.request.urlopen(req, timeout=1) as resp:
                    if resp.status == 200:
                        print("[AyurVision AI] Local Ollama server auto-started successfully!")
                        return
            except Exception:
                pass
        print("[AyurVision AI] Ollama auto-launch initiated.")
    except Exception as e:
        print(f"[AyurVision AI Warning] Could not auto-launch Ollama: {e}")

# Add project root directory and parent directory to sys.path
root_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir.parent))

import io
import cv2
import numpy as np
import base64
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory, session, Response, stream_with_context
from PIL import Image

# Ensure workspace root is at top of sys.path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

try:
    from config import (
        UPLOADS_DIR,
        PROCESSED_DIR,
        REPORTS_DIR,
        SUPPORTED_LANGUAGES,
        SECRET_KEY
    )
    from agents.validation_agent import LeafValidationAgent
    from agents.detection_agent import LeafDetectionAgent
    from agents.segmentation_agent import LeafSegmentationAgent
    from models.classifier import PlantClassifier
    from agents.verification_agent import PredictionVerificationAgent
    from rag.ingest import DocumentIngestor
    from rag.vector_db import VectorDBManager
    from rag.retriever import RAGRetriever
    from rag.llm_generator import GroundedLLMGenerator
    from agents.translation_agent import MultilingualTranslationAgent
    from agents.safety_agent import MedicalSafetyAgent
    from agents.explainability_agent import ExplainabilityAgent
    from db.database import DatabaseManager
    from services.pdf_generator import PDFMonographGenerator
    from services.ollama_service import OllamaChatService
except ImportError:
    from AyurVision_AI.config import (
        UPLOADS_DIR,
        PROCESSED_DIR,
        REPORTS_DIR,
        SUPPORTED_LANGUAGES,
        SECRET_KEY
    )
    from AyurVision_AI.agents.validation_agent import LeafValidationAgent
    from AyurVision_AI.agents.detection_agent import LeafDetectionAgent
    from AyurVision_AI.agents.segmentation_agent import LeafSegmentationAgent
    from AyurVision_AI.models.classifier import PlantClassifier
    from AyurVision_AI.agents.verification_agent import PredictionVerificationAgent
    from AyurVision_AI.rag.ingest import DocumentIngestor
    from AyurVision_AI.rag.vector_db import VectorDBManager
    from AyurVision_AI.rag.retriever import RAGRetriever
    from AyurVision_AI.rag.llm_generator import GroundedLLMGenerator
    from AyurVision_AI.agents.translation_agent import MultilingualTranslationAgent
    from AyurVision_AI.agents.safety_agent import MedicalSafetyAgent
    from AyurVision_AI.agents.explainability_agent import ExplainabilityAgent
    from AyurVision_AI.db.database import DatabaseManager
    from AyurVision_AI.services.pdf_generator import PDFMonographGenerator
    from AyurVision_AI.services.ollama_service import OllamaChatService

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = SECRET_KEY

# Server-side chat history storage (avoids Flask cookie 4KB overflow)
_chat_sessions = {}

def _get_chat_history():
    """Get chat history list for the current session, stored server-side."""
    if "_chat_id" not in session:
        session["_chat_id"] = str(uuid.uuid4())
    chat_id = session["_chat_id"]
    if chat_id not in _chat_sessions:
        _chat_sessions[chat_id] = []
    return _chat_sessions[chat_id]

def _set_chat_history(history):
    """Replace the chat history list for the current session."""
    if "_chat_id" not in session:
        session["_chat_id"] = str(uuid.uuid4())
    _chat_sessions[session["_chat_id"]] = history


# Instantiate Agentic Pipeline Modules
print("[AyurVision AI] Instantiating LeafValidationAgent...", flush=True)
validation_agent = LeafValidationAgent()

print("[AyurVision AI] Instantiating LeafDetectionAgent...", flush=True)
detection_agent = LeafDetectionAgent()

print("[AyurVision AI] Instantiating LeafSegmentationAgent...", flush=True)
segmentation_agent = LeafSegmentationAgent(padding_ratio=0.15)

print("[AyurVision AI] Instantiating PlantClassifier...", flush=True)
classifier = PlantClassifier()

print("[AyurVision AI] Instantiating PredictionVerificationAgent...", flush=True)
verification_agent = PredictionVerificationAgent(confidence_threshold=50.0)

print("[AyurVision AI] Instantiating VectorDBManager...", flush=True)
vector_db = VectorDBManager()

print("[AyurVision AI] Instantiating RAGRetriever...", flush=True)
retriever = RAGRetriever(vector_db=vector_db)

print("[AyurVision AI] Instantiating GroundedLLMGenerator...", flush=True)
llm_generator = GroundedLLMGenerator()

print("[AyurVision AI] Instantiating MultilingualTranslationAgent...", flush=True)
translation_agent = MultilingualTranslationAgent()

print("[AyurVision AI] Instantiating MedicalSafetyAgent...", flush=True)
safety_agent = MedicalSafetyAgent()

print("[AyurVision AI] Instantiating ExplainabilityAgent...", flush=True)
explainability_agent = ExplainabilityAgent()

print("[AyurVision AI] Instantiating DatabaseManager...", flush=True)
db_manager = DatabaseManager()

print("[AyurVision AI] Instantiating PDFMonographGenerator...", flush=True)
pdf_generator = PDFMonographGenerator()

print("[AyurVision AI] Instantiating OllamaChatService...", flush=True)
ollama_service = OllamaChatService()

print("[AyurVision AI] All pipeline modules instantiated successfully!", flush=True)

from config import SUPPORTED_LANGUAGES
LANG_NAME_MAP = SUPPORTED_LANGUAGES

NATIVE_HEADER_TEMPLATES = {
    "mr": {
        "title": "Marathi (मराठी)",
        "remedy": "🌿 शिफारस केलेली वनस्पती / उपाय:",
        "benefits": "📋 मुख्य फायदे आणि लक्षणे:",
        "prep": "☕ वापरण्याची पद्धत आणि सेवन प्रमाण:",
        "form": "💊 पारंपरिक आयुर्वेदिक औषधे:",
        "safety": "⚠️ सुरक्षा आणि खबरदारी:",
        "sources": "📚 संदर्भ ग्रंथ:",
        "no_info": "माझ्या ज्ञानकोशात याबद्दल पडताळलेली माहिती उपलब्ध नाही. कृपया तज्ज्ञ आयुर्वेदिक वैद्यांचा सल्ला घ्या."
    },
    "hi": {
        "title": "Hindi (हिंदी)",
        "remedy": "🌿 अनुशंसित औषधी पौधा / उपाय:",
        "benefits": "📋 मुख्य लाभ एवं संकेत:",
        "prep": "☕ सेवन विधि एवं मात्रा:",
        "form": "💊 पारंपरिक आयुर्वेदिक योग / औषधियाँ:",
        "safety": "⚠️ सुरक्षा एवं सावधानियां:",
        "sources": "📚 संदर्भ ग्रंथ:",
        "no_info": "मेरे ज्ञानकोश में इस विषय पर सत्यापित जानकारी उपलब्ध नहीं है। कृपया योग्य आयुर्वेदिक चिकित्सक से परामर्श लें।"
    },
    "sa": {
        "title": "Sanskrit (संस्कृतम्)",
        "remedy": "🌿 अनुशंसिता चौषधी / उपायः:",
        "benefits": "📋 प्रमुखाः लाभाः रोगाधिकारश्च:",
        "prep": "☕ सेवनविधिः मात्रा च:",
        "form": "💊 पारम्परिकानि चौषधानि:",
        "safety": "⚠️ सुरक्षा सावधानता च:",
        "sources": "📚 मूलग्रन्थाः:",
        "no_info": "मम ज्ञानकोशे अस्य विषयस्य प्रमाणीकृता सूचना नास्ति। कृपया कुशलम् आयुर्वेदवैद्यं सम्पर्कयन्तु।"
    },
    "en": {
        "title": "English",
        "remedy": "🌿 RECOMMENDED BOTANICAL / REMEDY:",
        "benefits": "📋 KEY BENEFITS & INDICATIONS:",
        "prep": "☕ PREPARATION & HOW TO CONSUME:",
        "form": "💊 TRADITIONAL FORMULATIONS:",
        "safety": "⚠️ SAFETY PRECAUTIONS:",
        "sources": "📚 SOURCES:",
        "no_info": "I do not have verified information on that in my knowledge base. Please consult a qualified Ayurvedic physician."
    }
}

def detect_target_language(user_message: str, requested_lang: str) -> tuple:
    """Detect language code and return (lang_code, lang_name, template_dict)."""
    msg = user_message.strip().lower()

    # Devanagari Script Analysis
    if any(ord(c) >= 0x0900 and ord(c) <= 0x097F for c in msg):
        # 1. Sanskrit Specific Keywords
        if any(w in msg for w in ["अस्मि", "अस्ति", "ज्वरितः", "शिरोवेदना", "भवामि", "अहम्", "तथा", "किम्", "भवति"]):
            return "sa", "Sanskrit (संस्कृतम्)", NATIVE_HEADER_TEMPLATES["sa"]
        # 2. Marathi Specific Keywords
        if any(w in msg for w in ["आहे", "नाही", "मला", "होतोय", "डोके", "डोकं", "ताप", "खोकला", "सर्दी", "पोट", "काय"]):
            return "mr", "Marathi (मराठी)", NATIVE_HEADER_TEMPLATES["mr"]
        # 3. Hindi Specific Keywords
        if any(w in msg for w in ["है", "मुझे", "हो", "दर्द", "बुखार", "खांसी", "सिर", "क्या"]):
            return "hi", "Hindi (हिंदी)", NATIVE_HEADER_TEMPLATES["hi"]

    # Dropdown Selection Check
    if requested_lang in NATIVE_HEADER_TEMPLATES:
        return requested_lang, NATIVE_HEADER_TEMPLATES[requested_lang]["title"], NATIVE_HEADER_TEMPLATES[requested_lang]
    elif requested_lang in SUPPORTED_LANGUAGES:
        lang_name = SUPPORTED_LANGUAGES[requested_lang]
        fallback_tpl = {
            "title": lang_name,
            "remedy": f"🌿 RECOMMENDED BOTANICAL / REMEDY ({lang_name}):",
            "benefits": f"📋 KEY BENEFITS & INDICATIONS ({lang_name}):",
            "prep": f"☕ PREPARATION & HOW TO CONSUME ({lang_name}):",
            "form": f"💊 TRADITIONAL FORMULATIONS ({lang_name}):",
            "safety": f"⚠️ SAFETY PRECAUTIONS ({lang_name}):",
            "sources": f"📚 SOURCES ({lang_name}):",
            "no_info": f"Information unavailable in {lang_name}."
        }
        return requested_lang, lang_name, fallback_tpl

    return "en", "English", NATIVE_HEADER_TEMPLATES["en"]


GENERAL_SYSTEM_PROMPT = """You are AyurVision AI, a friendly Ayurvedic health assistant.
For general greetings and small talk, respond warmly and briefly (under 50 words).
Do not mention plants, gardens, or identification unless the user specifically asks.
Let the user know they can ask about Ayurvedic plants, symptoms, or remedies.
You MUST write your entire response natively in {target_language}."""

HEALTH_SYSTEM_PROMPT_TEMPLATE = """You are AyurVision AI, an expert Ayurvedic clinical assistant.
CRITICAL MANDATE 1: You must answer using ONLY the factual information present in the CONTEXT block below. Do NOT use outside knowledge. Zero hallucinations allowed.
CRITICAL MANDATE 2: LANGUAGE REQUIREMENT:
You MUST respond 100% natively in {target_language}.
- Use these EXACT native section headers in your response:

{remedy_header}
[Plant Name & Botanical Name in brackets translated into {target_language}]

{benefits_header}
• [Bullet points of benefits translated into {target_language}]

{prep_header}
[Step-by-step instructions translated into {target_language}]

{form_header}
• [Formulations listed in context in {target_language}]

{safety_header}
• [Safety advice translated into {target_language}]

{sources_header}
• [Cite source books, e.g. API, AFI, Charaka Samhita, WHO]

- Do NOT invent English transliterations like "Preparation". Translate all content 100% into {target_language}.

CONTEXT:
{retrieved_chunks}"""


# Background PDF Ingestion Thread
def auto_ingest_knowledge_base():
    try:
        res = vector_db.search("medicinal plant", top_k=1)
        if not res:
            print("[AyurVision AI] Vector DB empty. Indexing KnowledgeBase in background...")
            ingestor = DocumentIngestor()
            chunks = ingestor.extract_text_chunks()
            if not chunks:
                try:
                    from rag.ayurvedic_kb import AYURVEDIC_KNOWLEDGE_BASE
                except ImportError:
                    from AyurVision_AI.rag.ayurvedic_kb import AYURVEDIC_KNOWLEDGE_BASE
                chunks = []
                for pkey, pdata in AYURVEDIC_KNOWLEDGE_BASE.items():
                    monograph_text = (
                        f"Ayurvedic Botanical Monograph for {pdata['common_name']} ({pdata['scientific_name']}). "
                        f"Sanskrit Name: {pdata['sanskrit_name']}. Rasa (Taste) & Virya: {pdata['rasa']}. "
                        f"Dosha Action: {pdata['dosha_effect']}. "
                        f"Therapeutic Uses: {', '.join(pdata['therapeutic_uses'])}. "
                        f"Important Formulations: {', '.join(pdata['important_formulations'])}. "
                        f"Parts Used: {pdata['parts_used']}."
                    )
                    chunks.append({
                        "text": monograph_text,
                        "source": "Ayurvedic Pharmacopoeia of India (API) Monograph",
                        "page": 1
                    })
            if chunks:
                vector_db.add_chunks(chunks)
                print(f"[AyurVision AI] Ingestion complete. Indexing {len(chunks)} chunks.")
    except Exception as e:
        print(f"[AyurVision AI Background Ingest Warning] {e}")

# Ensure background PDF ingestion thread only runs once (preventing double execution in Flask debug reloader)
if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or not app.debug:
    threading.Thread(target=auto_ingest_knowledge_base, daemon=True).start()


def bgr_to_base64(image_bgr: np.ndarray) -> str:
    _, buffer = cv2.imencode('.jpg', image_bgr)
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

@app.route("/")
def index():
    return render_template("index.html", languages=SUPPORTED_LANGUAGES)

@app.route("/api/predict", methods=["POST"])
def predict():
    file = request.files.get("file") or request.files.get("image")
    if not file or file.filename == "":
        print("[Upload Error] No image file provided in request.", flush=True)
        return jsonify({"error": "No image file provided."}), 400

    print(f"\n------------------------------------------------------------------------", flush=True)
    print(f"[IMAGE UPLOAD] Received image: '{file.filename}'", flush=True)
    file_bytes = file.read()

    # Convert bytes to cv2 BGR
    nparr = np.frombuffer(file_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Module 1: Validation Agent
    val_result = validation_agent.validate(file_bytes)
    is_blurry = not val_result["is_valid"]

    if is_blurry:
        print(f"[IMAGE VALIDATION RECOVERY] Image is blurry ({val_result['reason']}). Bypassing segmentation & evaluating ViT on Original Image!", flush=True)
        segmented_bgr = image_bgr
        cls_result = classifier.predict(image_bgr, original_bgr=image_bgr)
        cls_result["used_vit"] = True
    else:
        print(f"[IMAGE VALIDATION PASSED] Quality score: {val_result['quality_score']:.1f}/100", flush=True)
        # Module 2: Detection Agent
        det_result = detection_agent.detect_and_crop(image_bgr)
        cropped_bgr = det_result["cropped_leaf_bgr"]
        selected_box = det_result["selected_box"]

        # Module 3: Segmentation Agent (Preserving 10-20% natural bg)
        seg_result = segmentation_agent.segment_with_natural_bg(image_bgr, box=selected_box)
        segmented_bgr = seg_result["segmented_bgr"]

        # Module 4: Classifier (ConvNeXt uses segmented_bgr, ViT uses image_bgr unsegmented)
        cls_result = classifier.predict(segmented_bgr, original_bgr=image_bgr)

    # If ViT was selected or image was blurry, use unsegmented original image for heatmap and display
    display_target_bgr = image_bgr if cls_result.get("used_vit", False) else segmented_bgr

    print(f"[PLANT IDENTIFIED] Class: '{cls_result['raw_class_name']}' | Confidence: {cls_result['top_confidence']:.2f}%", flush=True)

    # Module 5: Verification Agent
    ver_result = verification_agent.verify(cls_result)
    print(f"[PREDICTION VERIFIED] Final Class: '{ver_result['verified_class']}' | Status: {ver_result['verification_status']}", flush=True)
    print(f"------------------------------------------------------------------------\n", flush=True)

    # Module 10: Explainability Agent
    heatmap_bgr = explainability_agent.generate_attention_heatmap(display_target_bgr)
    botanical_explanation = explainability_agent.get_botanical_explanation(cls_result["predicted_class"])

    # Base64 encodings for frontend preview
    original_b64 = bgr_to_base64(image_bgr)
    segmented_b64 = bgr_to_base64(display_target_bgr)
    heatmap_b64 = bgr_to_base64(heatmap_bgr)

    # Database logging
    pred_id = db_manager.log_prediction(
        image_filename=file.filename,
        predicted_class=ver_result["verified_class"],
        confidence=cls_result["top_confidence"],
        is_valid=True,
        quality_score=val_result["quality_score"],
        top5_predictions=cls_result["top5_predictions"]
    )

    model_name_str = "Vision Transformer (ViT-Base)" if cls_result.get("used_vit", False) else "ConvNeXt-Tiny"

    return jsonify({
        "success": True,
        "prediction_id": pred_id,
        "predicted_class": ver_result["verified_class"],
        "raw_class_name": cls_result["raw_class_name"],
        "confidence": cls_result["top_confidence"],
        "is_unknown": cls_result["is_unknown"],
        "verification_status": ver_result["verification_status"],
        "rag_eligible": ver_result["rag_eligible"],
        "model_used": model_name_str,
        "used_vit": cls_result.get("used_vit", False),
        "top5": cls_result["top5_predictions"],
        "validation_metrics": val_result["details"],
        "images": {
            "original": original_b64,
            "segmented": segmented_b64,
            "heatmap": heatmap_b64
        },
        "botanical_traits": botanical_explanation["key_botanical_traits"]
    })

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json or {}
    raw_query = data.get("message") or data.get("query")
    user_message = raw_query.strip() if isinstance(raw_query, str) else ""

    raw_plant = data.get("plant_name")
    plant_name = raw_plant.strip() if isinstance(raw_plant, str) else ""
    prediction_id = data.get("prediction_id", 0)
    stream_mode = data.get("stream", True)

    if not user_message:
        return jsonify({"error": "Query text is required."}), 400

    # Get server-side chat history for this session
    chat_history = _get_chat_history()

    # Appends user message to chat history
    chat_history.append({"role": "user", "content": user_message})

    raw_lang = data.get("language") or data.get("lang") or "en"
    lang_code, target_lang_name, tpl_headers = detect_target_language(user_message, raw_lang)
    print(f"[Chat] Target Language: {target_lang_name} (code: {lang_code})", flush=True)

    reply_text = ""
    mode = "HEALTH_QUERY"
    is_fallback = False
    system_prompt = None
    fallback_msg = tpl_headers.get("no_info", "Information unavailable.")

    try:
        # Step 1: Fast-Path classification (0ms)
        mode = ollama_service.classify_message(user_message=user_message)
        print(f"[Chat] Classification: {mode} | Message: '{user_message[:50]}'", flush=True)
        translated_query = translation_agent.translate_to_english(user_message)
        print(f"[Chat] Translated query: '{translated_query[:80]}'", flush=True)

        # Step 2: Handle response generation based on mode
        if mode == "GENERAL":
            system_prompt = GENERAL_SYSTEM_PROMPT.replace("{target_language}", target_lang_name)
            print(f"[Chat] Using GENERAL system prompt ({len(system_prompt)} chars)", flush=True)
        else:
            # HEALTH_QUERY mode: Retrieve chunks from vector knowledge base
            target_plant = None if not plant_name or plant_name in ["General Ayurvedic Query", "Unknown Plant"] else plant_name
            print(f"[Chat] HEALTH_QUERY: retrieving chunks for plant={target_plant}, query='{translated_query[:50]}'", flush=True)
            retrieved_chunks = retriever.get_retrieved_chunks(query=translated_query, plant_name=target_plant)

            if not retrieved_chunks or not retrieved_chunks.strip():
                is_fallback = True
                print(f"[Chat] No chunks found, using fallback message", flush=True)
            else:
                if len(retrieved_chunks) > 1500:
                    retrieved_chunks = retrieved_chunks[:1500] + "\n...[truncated for conciseness]"
                system_prompt = (
                    HEALTH_SYSTEM_PROMPT_TEMPLATE
                    .replace("{retrieved_chunks}", retrieved_chunks)
                    .replace("{target_language}", target_lang_name)
                    .replace("{remedy_header}", tpl_headers["remedy"])
                    .replace("{benefits_header}", tpl_headers["benefits"])
                    .replace("{prep_header}", tpl_headers["prep"])
                    .replace("{form_header}", tpl_headers["form"])
                    .replace("{safety_header}", tpl_headers["safety"])
                    .replace("{sources_header}", tpl_headers["sources"])
                )
                print(f"[Chat] Built HEALTH system prompt for {target_lang_name} ({len(system_prompt)} chars)", flush=True)

    except ConnectionError:
        if chat_history and chat_history[-1]["content"] == user_message:
            chat_history.pop()
        session.modified = True
        print(f"[Chat] ConnectionError in setup phase", flush=True)
        return jsonify({
            "error": "ollama_unreachable",
            "message": "Chat is temporarily unavailable. Local Ollama server is offline."
        }), 503
    except Exception as e:
        print(f"[Chat Route Error] Unexpected error in setup: {type(e).__name__}: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": "internal_error",
            "message": f"An internal error occurred: {str(e)}"
        }), 500

    # Keep only last 6 messages to prevent context bloat over SSH tunnel
    recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
    messages_payload = [dict(msg) for msg in recent_history]
    if messages_payload and messages_payload[-1]["role"] == "user":
        messages_payload[-1]["content"] = translated_query
    print(f"[Chat] Building payload: {len(messages_payload)} messages (from total history: {len(chat_history)}), stream={stream_mode}", flush=True)

    # Stream Mode (Server-Sent Events)
    if stream_mode:
        def generate():
            nonlocal reply_text
            try:
                yield f"data: {json.dumps({'mode': mode})}\n\n"
                if is_fallback:
                    reply_text = fallback_msg
                    yield f"data: {json.dumps({'chunk': fallback_msg})}\n\n"
                else:
                    try:
                        stream_timeout = 120 if mode == "HEALTH_QUERY" else 60
                        print(f"[Chat Stream] Starting Ollama stream: model={ollama_service.model}, timeout={stream_timeout}s, prompt_len={len(system_prompt or '')} chars", flush=True)
                        for token in ollama_service.call_chat_stream(messages=messages_payload, system_prompt=system_prompt, timeout=stream_timeout):
                            reply_text += token
                            yield f"data: {json.dumps({'chunk': token})}\n\n"
                        print(f"[Chat Stream] Streaming complete: {len(reply_text)} chars", flush=True)
                    except ConnectionError:
                        yield f"data: {json.dumps({'error': 'ollama_unreachable', 'message': 'Local Ollama server is offline.'})}\n\n"
                        return
                    except (TimeoutError, OSError) as e:
                        print(f"[Chat Stream Error] Timeout/OS error during streaming: {e}", flush=True)
                        yield f"data: {json.dumps({'error': 'timeout', 'message': f'Response timed out: {e}'})}\n\n"
                        return
                    except Exception as e:
                        print(f"[Chat Stream Error] Unexpected error during streaming: {e}", flush=True)
                        yield f"data: {json.dumps({'error': 'stream_error', 'message': f'Streaming error: {e}'})}\n\n"
                        return

                # Apply Medical Safety Guard
                try:
                    safety_res = safety_agent.apply_safety_guard(user_message, reply_text)
                    guarded_answer = safety_res["guarded_answer"]
                    if guarded_answer != reply_text:
                        if guarded_answer.startswith(reply_text):
                            extra_text = guarded_answer[len(reply_text):]
                        else:
                            extra_text = "\n\n" + guarded_answer
                        reply_text = guarded_answer
                        yield f"data: {json.dumps({'chunk': extra_text})}\n\n"
                except Exception as e:
                    print(f"[Chat Stream Warning] Safety guard error (non-fatal): {e}", flush=True)

                # Append assistant message to server-side chat history
                chat_history.append({"role": "assistant", "content": reply_text})
                if len(chat_history) > 20:
                    _set_chat_history(chat_history[-20:])

                try:
                    db_manager.log_chat(
                        prediction_id=prediction_id,
                        plant_name=plant_name if plant_name else "Chat Query",
                        user_query=user_message,
                        bot_answer=reply_text,
                        language="en",
                        citations=[]
                    )
                except Exception:
                    pass

                yield f"data: {json.dumps({'done': True, 'reply': reply_text})}\n\n"

            except Exception as e:
                print(f"[Chat Stream FATAL] Unhandled error in generator: {e}", flush=True)
                yield f"data: {json.dumps({'error': 'fatal', 'message': f'Server error: {e}'})}\n\n"

        return Response(stream_with_context(generate()), mimetype="text/event-stream")

    # Non-Streaming Mode
    try:
        if is_fallback:
            reply_text = fallback_msg
        else:
            reply_text = ollama_service.call_chat(messages=messages_payload, system_prompt=system_prompt)

        safety_res = safety_agent.apply_safety_guard(user_message, reply_text)
        reply_text = safety_res["guarded_answer"]
    except ConnectionError:
        if chat_history and chat_history[-1]["content"] == user_message:
            chat_history.pop()
        session.modified = True
        return jsonify({
            "error": "ollama_unreachable",
            "message": "Chat is temporarily unavailable. Local Ollama server is offline."
        }), 503

    chat_history.append({"role": "assistant", "content": reply_text})
    if len(chat_history) > 20:
        _set_chat_history(chat_history[-20:])

    try:
        db_manager.log_chat(
            prediction_id=prediction_id,
            plant_name=plant_name if plant_name else "Chat Query",
            user_query=user_message,
            bot_answer=reply_text,
            language="en",
            citations=[]
        )
    except Exception:
        pass

    return jsonify({
        "success": True,
        "reply": reply_text,
        "answer": reply_text,
        "mode": mode
    })

@app.route("/api/export-pdf", methods=["POST"])
def export_pdf():
    data = request.json or {}
    pdf_path = pdf_generator.generate_pdf(prediction_data=data)
    filename = Path(pdf_path).name
    return jsonify({
        "success": True,
        "filename": filename,
        "download_url": f"/api/download-report/{filename}"
    })

@app.errorhandler(Exception)
def handle_global_exception(e):
    import traceback
    print("\n========================================================================", flush=True)
    print(f"[UNHANDLED SERVER ERROR] {type(e).__name__}: {str(e)}", flush=True)
    traceback.print_exc()
    print("========================================================================\n", flush=True)
    return jsonify({
        "success": False,
        "error": type(e).__name__,
        "message": f"Server Error: {str(e)}"
    }), 500

if __name__ == "__main__":
    ensure_local_ollama_running()
    print("[AyurVision AI] Starting application server on http://localhost:5000", flush=True)
    app.run(host="0.0.0.0", port=5000, debug=False)
