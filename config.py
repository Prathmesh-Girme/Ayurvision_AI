import os
from pathlib import Path

# ==========================================================
# Base Directories
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# ==========================================================
# Trained model files (relative to the project folder)
# ==========================================================
TRAINED_MODELS_DIR = BASE_DIR / "trained_models"

CONVNEXT_MODEL_PATH = TRAINED_MODELS_DIR / "convnext" / "checkpoints" / "best_convnext_model.pth"
EXISTING_MODEL_PATH = CONVNEXT_MODEL_PATH if CONVNEXT_MODEL_PATH.exists() else PROJECT_ROOT / "Model" / "models" / "best_model.pth"

CONVNEXT_CLASS_NAMES = TRAINED_MODELS_DIR / "convnext" / "class_names.json"
EXISTING_CLASS_NAMES = CONVNEXT_CLASS_NAMES if CONVNEXT_CLASS_NAMES.exists() else PROJECT_ROOT / "Model" / "results" / "class_names.json"

VIT_MODEL_PATH = TRAINED_MODELS_DIR / "VITMODEL" / "best_model_weights_new.pth"
VIT_CLASS_MAPPING_PATH = TRAINED_MODELS_DIR / "VITMODEL" / "class_mapping.json"

KNOWLEDGE_BASE_DIR = BASE_DIR / "KnowledgeBase"

# AyurVision AI Specific Storage
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = DATA_DIR / "vector_db"
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"
DATABASE_PATH = DATA_DIR / "ayurvision.db"

# Create required directories
for d in [DATA_DIR, VECTOR_DB_DIR, UPLOADS_DIR, PROCESSED_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Model Parameters & Thresholds
# ==========================================================
VIT_MODEL_NAME = "vit_base_patch16_224"
IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.70  # Below 70%, classify as Unknown / Low Confidence

# Quality Validation Thresholds
MIN_LAPLACIAN_VAR = 70.0    # Blur threshold
MIN_COLOR_SATURATION = 20.0  # Grayscale check
MIN_LEAF_AREA_RATIO = 0.05   # Foliage presence check
MIN_IMAGE_DIMENSION = 150    # Minimum width/height in pixels

# Segmentation Context
NATURAL_BG_PADDING_RATIO = 0.15  # Preserve 15% natural background padding around leaf

# ==========================================================
# RAG & Multilingual Settings
# ==========================================================
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# Ollama Local LLM Configuration
OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
# WARNING: The default SECRET_KEY below is for local dev only.
# Set a unique SECRET_KEY environment variable before public or production deployment.
SECRET_KEY = os.getenv("SECRET_KEY", "ayurvision_secret_key_2026")

# Legacy Gemini API Constants
# Set the GEMINI_API_KEY environment variable. Never write the key in this file.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME = "gemini-flash-latest"


SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi (हिंदी)",
    "mr": "Marathi (मराठी)",
    "sa": "Sanskrit (संस्कृतम्)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "ml": "Malayalam (മലയാളം)",
    "gu": "Gujarati (ગુજરાતી)",
    "bn": "Bengali (বাংলা)",
    "pa": "Punjabi (ਪੰਜਾਬੀ)",
    "ur": "Urdu (اردو)",
    "or": "Odia (ଓଡ଼ିଆ)"
}

# General Safety Disclaimer
SAFETY_DISCLAIMER = (
    "Disclaimer: AyurVision AI provides Ayurvedic botanical and traditional knowledge "
    "for educational purposes only. It is not a substitute for professional medical advice, "
    "diagnosis, or treatment. Always consult a qualified Ayurvedic physician before using any medicinal plant."
)