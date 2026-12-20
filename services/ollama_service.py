import json
import re
import urllib.request
import urllib.error
from config import OLLAMA_API_URL, OLLAMA_MODEL

import requests as req_lib

class OllamaChatService:
    """
    Service layer for communicating with local Ollama instance (http://localhost:11434/api/chat).
    Model is read dynamically from config.OLLAMA_MODEL.
    Optimized for high-speed local inference (< 2s latency) with streaming support.
    """

    DEFAULT_OPTIONS = {
        "num_ctx": 4096,
        "num_predict": 600,
        "temperature": 0.3,
        "num_gpu": 99,
        "num_thread": 4,
        "num_batch": 512
    }

    def __init__(self, api_url: str = OLLAMA_API_URL, model: str = OLLAMA_MODEL):
        self.api_url = api_url
        self.model = model

    def call_chat(self, messages: list, system_prompt: str = None, model: str = None, timeout: int = 60) -> str:
        """
        Sends messages to Ollama /api/chat REST endpoint with optimized parameters.
        """
        target_model = model or self.model
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        payload = {
            "model": target_model,
            "messages": full_messages,
            "stream": False,
            "options": self.DEFAULT_OPTIONS,
            "keep_alive": "1h"
        }

        try:
            resp = req_lib.post(self.api_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            result_json = resp.json()
            if "message" in result_json and "content" in result_json["message"]:
                return result_json["message"]["content"].strip()
            raise RuntimeError(f"Unexpected response structure from Ollama: {result_json}")
        except req_lib.exceptions.Timeout as e:
            raise TimeoutError(f"Ollama execution timed out after {timeout} seconds: {e}")
        except req_lib.exceptions.ConnectionError as e:
            raise ConnectionError(f"Cannot connect to local Ollama server at {self.api_url}. Please ensure 'ollama serve' is running. Error: {e}")
        except Exception as e:
            raise RuntimeError(f"Ollama execution error: {e}")

    def call_chat_stream(self, messages: list, system_prompt: str = None, model: str = None, timeout: int = 60):
        """
        Streams token chunks from Ollama /api/chat REST endpoint iteratively using requests.iter_lines().
        """
        target_model = model or self.model
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        payload = {
            "model": target_model,
            "messages": full_messages,
            "stream": True,
            "options": self.DEFAULT_OPTIONS,
            "keep_alive": "1h"
        }

        try:
            response = req_lib.post(
                self.api_url,
                json=payload,
                stream=True,
                timeout=timeout
            )
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    chunk_json = json.loads(line.decode("utf-8"))
                    if "message" in chunk_json and "content" in chunk_json["message"]:
                        token = chunk_json["message"]["content"]
                        if token:
                            yield token
                except Exception:
                    continue
        except req_lib.exceptions.Timeout as e:
            raise TimeoutError(f"Ollama streaming timed out: {e}")
        except req_lib.exceptions.ConnectionError as e:
            raise ConnectionError(f"Cannot connect to Ollama at {self.api_url}: {e}")
        except Exception as e:
            raise RuntimeError(f"Ollama streaming error: {e}")

    def classify_message(self, user_message: str) -> str:
        """
        Fast-Path Classifier: Uses instant regex/keyword pattern matching first (0ms),
        falling back to single Ollama call only if pattern is completely ambiguous.
        """
        msg_clean = user_message.lower().strip()

        # 1. Instant General Match Patterns
        general_patterns = [
            r"^(hi|hello|hey|greetings|good morning|good afternoon|good evening|namaste)([\s!,.]|$)",
            r"^(how are you|who are you|what is your name|what can you do|help|who created you)([\s?!,.]|$)",
            r"^(thanks|thank you|awesome|great|ok|okay|bye|goodbye)([\s!,.]|$)"
        ]
        
        # 2. Instant Health / Ayurvedic Match Keywords
        health_keywords = [
            "cough", "fever", "cold", "pain", "headache", "dosage", "remedy", "remedies",
            "herb", "herbal", "plant", "tulsi", "vasaka", "neem", "ashwagandha", "giloy",
            "ginger", "turmeric", "benefit", "benefits", "use", "uses", "cure", "treatment",
            "preparation", "ayurveda", "ayurvedic", "side effect", "ingredient", "recipe",
            "symptom", "disease", "illness", "monograph", "formulation", "rasa", "dosha"
        ]

        # Check health keywords first
        if any(kw in msg_clean for kw in health_keywords):
            return "HEALTH_QUERY"

        # Check general patterns next
        if any(re.search(pat, msg_clean) for pat in general_patterns):
            return "GENERAL"

        # Fallback to lightweight single-turn LLM classification call if pattern is ambiguous
        prompt_text = f"""Classify the following user message as exactly one label: GENERAL or HEALTH_QUERY.
HEALTH_QUERY = the user is asking about a plant's medicinal use, a symptom,
a remedy, dosage, or anything Ayurvedic/health-related.
GENERAL = anything else (greetings, small talk, app usage questions, etc).
Respond with only the single label, nothing else.

Message: "{user_message}"
Label:"""

        single_msg = [{"role": "user", "content": prompt_text}]
        try:
            raw_res = self.call_chat(messages=single_msg, timeout=15)
            cleaned = raw_res.strip().upper()
            if "GENERAL" in cleaned and "HEALTH" not in cleaned:
                return "GENERAL"
            return "HEALTH_QUERY"
        except ConnectionError:
            raise
        except Exception as e:
            print(f"[OllamaChatService Warning] Classification ambiguous: {e}. Defaulting to HEALTH_QUERY.")
            return "HEALTH_QUERY"
