import sqlite3
import json
from pathlib import Path
from datetime import datetime
try:
    from config import DATABASE_PATH
except ImportError:
    from AyurVision_AI.config import DATABASE_PATH

class DatabaseManager:
    """
    Database Manager for logging predictions, leaf validation metrics, and multilingual chat history.
    """

    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        # Predictions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_filename TEXT,
                predicted_class TEXT,
                confidence REAL,
                is_valid INTEGER,
                quality_score REAL,
                top5_json TEXT,
                timestamp TEXT
            )
        """)

        # Chat history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER,
                plant_name TEXT,
                user_query TEXT,
                bot_answer TEXT,
                language TEXT,
                citations_json TEXT,
                timestamp TEXT,
                FOREIGN KEY(prediction_id) REFERENCES predictions(id)
            )
        """)

        conn.commit()
        conn.close()

    def log_prediction(self, image_filename: str, predicted_class: str, confidence: float, is_valid: bool, quality_score: float, top5_predictions: list) -> int:
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        now_str = datetime.now().isoformat()
        
        cursor.execute("""
            INSERT INTO predictions (image_filename, predicted_class, confidence, is_valid, quality_score, top5_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            image_filename,
            predicted_class,
            confidence,
            1 if is_valid else 0,
            quality_score,
            json.dumps(top5_predictions),
            now_str
        ))
        
        pred_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return pred_id

    def log_chat(self, prediction_id: int, plant_name: str, user_query: str, bot_answer: str, language: str, citations: list):
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        now_str = datetime.now().isoformat()

        cursor.execute("""
            INSERT INTO chat_history (prediction_id, plant_name, user_query, bot_answer, language, citations_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            prediction_id,
            plant_name,
            user_query,
            bot_answer,
            language,
            json.dumps(citations),
            now_str
        ))

        conn.commit()
        conn.close()
