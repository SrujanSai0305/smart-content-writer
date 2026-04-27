from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import pytesseract
import cv2
import numpy as np
import base64
import io
import json
import os
import time
import requests
import logging
import platform
import shutil
import re
from dotenv import load_dotenv
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("smart-writer")

# ══════════════════════════════════════════════════════════════════
#  DATABASE — listings.db
# ══════════════════════════════════════════════════════════════════
DB_PATH = os.path.join(os.path.dirname(__file__), "listings.db")

def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def db_init():
    with db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS listings (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                ts          TEXT NOT NULL,
                platform    TEXT,
                language    TEXT,
                category    TEXT,
                title       TEXT,
                features    TEXT,
                description TEXT,
                audience    TEXT,
                tags        TEXT,
                vision      TEXT,
                ocr         TEXT,
                scores      TEXT,
                image_name  TEXT,
                provider    TEXT,
                model       TEXT
            )
        """)
        conn.commit()
    log.info(f"Database ready: {DB_PATH}")

def db_save_listing(listing, scores, vision, ocr, platform, language, category, image_name, provider, model):
    try:
        with db_connect() as conn:
            conn.execute("""
                INSERT INTO listings
                    (ts, platform, language, category, title, features, description,
                     audience, tags, vision, ocr, scores, image_name, provider, model)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                time.strftime("%Y-%m-%d %H:%M:%S"),
                platform, language, category,
                listing.get("title",""),
                listing.get("features",""),
                listing.get("description",""),
                listing.get("audience",""),
                listing.get("tags",""),
                vision[:2000] if vision else "",
                ocr[:500] if ocr else "",
                json.dumps(scores),
                image_name or "",
                provider or "",
                model or "",
            ))
            conn.commit()
            log.info(f"Listing saved to DB [{platform}] {listing.get('title','')[:50]}")
    except Exception as e:
        log.error(f"DB save failed: {e}")

def db_get_history(limit=50, platform=None):
    try:
        with db_connect() as conn:
            if platform and platform != "All":
                rows = conn.execute(
                    "SELECT * FROM listings WHERE platform=? ORDER BY id DESC LIMIT ?",
                    (platform, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM listings ORDER BY id DESC LIMIT ?",
                    (limit,)
                ).fetchall()
            return [dict(r) for r in rows]
    except Exception as e:
        log.error(f"DB fetch failed: {e}")
        return []

def db_delete_listing(listing_id):
    try:
        with db_connect() as conn:
            conn.execute("DELETE FROM listings WHERE id=?", (listing_id,))
            conn.commit()
        return True
    except Exception as e:
        log.error(f"DB delete failed: {e}")
        return False

def db_get_stats():
    try:
        with db_connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0]
            by_platform = conn.execute(
                "SELECT platform, COUNT(*) as cnt FROM listings GROUP BY platform ORDER BY cnt DESC"
            ).fetchall()
            recent = conn.execute(
                "SELECT ts FROM listings ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return {
                "total": total,
                "by_platform": [{"platform": r[0], "count": r[1]} for r in by_platform],
                "last_generated": recent[0] if recent else None,
            }
    except Exception as e:
        log.error(f"DB stats failed: {e}")
        return {"total": 0, "by_platform": [], "last_generated": None}

import sqlite3

# ══════════════════════════════════════════════════════════════════
#  BUG FIX: parse_llm_json
#  Old code: text.split("```json")[1].split("```").strip()
#            ↑ .split("```") returns a LIST — list has no .strip()
#  Fix:      text.split("```json")[1].split("```")[0].strip()
#            ↑ grab index [0] (the content before next ```) THEN strip
# ══════════════════════════════════════════════════════════════════
def parse_llm_json(text):
    text = text.strip()
    match = re.search(r'```(?:json)?(.*?)```', text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    # Belt-and-suspenders: find outermost { }
    start, end = text.find('{'), text.rfind('}')
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)

# ══════════════════════════════════════════════════════════════════
#  API KEYS  — set via environment variables
# ══════════════════════════════════════════════════════════════════
GROQ_API_KEYS      = [k.strip() for k in os.environ.get("GROQ_API_KEYS","").split(",") if k.strip()]
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY","")
TOGETHER_API_KEY   = os.environ.get("TOGETHER_API_KEY","")
GEMINI_API_KEY     = os.environ.get("GEMINI_API_KEY","")
CEREBRAS_API_KEY   = os.environ.get("CEREBRAS_API_KEY","")
SERPAPI_KEY        = os.environ.get("SERPAPI_KEY","")

# Auto-detect Tesseract path (Windows + Linux/Mac compatible)
if platform.system() == "Windows":
    _tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
else:
    _tess = shutil.which("tesseract") or "/usr/bin/tesseract"
pytesseract.pytesseract.tesseract_cmd = _tess

app = Flask(__name__, static_folder="static")
CORS(app)
db_init()

# ══════════════════════════════════════════════════════════════════
#  PROVIDER REGISTRY
# ══════════════════════════════════════════════════════════════════
PROVIDERS = {
    "groq": {
        "name": "Groq", "type": "openai_compat",
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "auth": lambda k: {"Authorization": f"Bearer {k}"},
        "keys": GROQ_API_KEYS,
        "text_models":   ["llama-3.3-70b-versatile","llama-3.1-70b-versatile","mixtral-8x7b-32768","llama3-70b-8192","gemma2-9b-it"],
        "vision_models": ["meta-llama/llama-4-scout-17b-16e-instruct","llama-3.2-90b-vision-preview","llama-3.2-11b-vision-preview"],
        "enabled": bool(GROQ_API_KEYS),
    },
    "cerebras": {
        "name": "Cerebras", "type": "openai_compat",
        "base_url": "https://api.cerebras.ai/v1/chat/completions",
        "auth": lambda k: {"Authorization": f"Bearer {k}"},
        "keys": [CEREBRAS_API_KEY] if CEREBRAS_API_KEY else [],
        "text_models":   ["llama-3.3-70b","llama3.1-70b","llama3.1-8b"],
        "vision_models": [],
        "enabled": bool(CEREBRAS_API_KEY),
    },
    "openrouter": {
        "name": "OpenRouter", "type": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1/chat/completions",
        "auth": lambda k: {"Authorization": f"Bearer {k}", "HTTP-Referer": "https://smart-content-writer.app", "X-Title": "Smart Content Writer"},
        "keys": [OPENROUTER_API_KEY] if OPENROUTER_API_KEY else [],
        "text_models":   ["meta-llama/llama-3.3-70b-instruct:free","mistralai/mistral-7b-instruct:free","google/gemma-2-9b-it:free","meta-llama/llama-3.1-8b-instruct:free"],
        "vision_models": ["meta-llama/llama-4-scout:free","google/gemini-2.0-flash-exp:free"],
        "enabled": bool(OPENROUTER_API_KEY),
    },
    "together": {
        "name": "Together AI", "type": "openai_compat",
        "base_url": "https://api.together.xyz/v1/chat/completions",
        "auth": lambda k: {"Authorization": f"Bearer {k}"},
        "keys": [TOGETHER_API_KEY] if TOGETHER_API_KEY else [],
        "text_models":   ["meta-llama/Llama-3-70b-chat-hf","mistralai/Mixtral-8x7B-Instruct-v0.1"],
        "vision_models": ["meta-llama/Llama-3.2-90B-Vision-Instruct-Turbo","meta-llama/Llama-3.2-11B-Vision-Instruct-Turbo"],
        "enabled": bool(TOGETHER_API_KEY),
    },
    "gemini": {
        "name": "Google Gemini", "type": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/models",
        "auth": lambda k: {},
        "keys": [GEMINI_API_KEY] if GEMINI_API_KEY else [],
        "text_models":   ["gemini-1.5-flash"],
        "vision_models": ["gemini-1.5-flash"],
        "enabled": bool(GEMINI_API_KEY),
    },
}

PROVIDER_ORDER = ["groq","cerebras","openrouter","together","gemini"]

# ── Key health ───────────────────────────────────────────────────
MAX_KEY_FAILS  = 3
KEY_COOLDOWN_S = 120
REQUEST_TIMEOUT = 30

_key_health: dict = {}
_key_cursor: dict = {p: 0 for p in PROVIDERS}
_stats = {"total_calls":0,"provider_hits":{p:0 for p in PROVIDERS},"provider_fails":{p:0 for p in PROVIDERS},"key_rotations":0,"model_fallbacks":0,"provider_fallbacks":0}
_phone_sessions = {}

def _is_key_healthy(key):
    info = _key_health.get(key)
    if not info: return True
    if info["fails"] >= MAX_KEY_FAILS:
        if time.time() < info["reset_at"]: return False
        _key_health[key]["fails"] = 0
    return True

def _mark_key_fail(key):
    info = _key_health.setdefault(key, {"fails":0,"reset_at":0})
    info["fails"] += 1; info["reset_at"] = time.time() + KEY_COOLDOWN_S
    log.warning(f"Key ...{key[-8:]} failed ({info['fails']}/{MAX_KEY_FAILS})")

def _mark_key_ok(key):
    if key in _key_health: _key_health[key]["fails"] = 0

def _next_key(provider_id):
    keys = PROVIDERS[provider_id]["keys"]
    if not keys: return None
    n = len(keys); start = _key_cursor[provider_id]
    for i in range(n):
        idx = (start+i)%n; key = keys[idx]
        if _is_key_healthy(key):
            _key_cursor[provider_id] = (idx+1)%n
            return key
    return None

# ── OpenAI-compatible call ────────────────────────────────────────
def _call_openai(provider_id, messages, model, max_tokens, temperature):
    p = PROVIDERS[provider_id]
    key = _next_key(provider_id)
    if not key: raise RuntimeError(f"[{provider_id}] No healthy keys")
    headers = {"Content-Type":"application/json", **p["auth"](key)}
    resp = requests.post(p["base_url"], headers=headers,
        json={"model":model,"messages":messages,"max_tokens":max_tokens,"temperature":temperature},
        timeout=REQUEST_TIMEOUT)
    if resp.status_code == 429: _mark_key_fail(key); raise RuntimeError(f"[{provider_id}/{model}] Rate-limited")
    if resp.status_code == 401: _mark_key_fail(key); raise RuntimeError(f"[{provider_id}/{model}] Auth failed")
    if resp.status_code >= 500: _mark_key_fail(key); raise RuntimeError(f"[{provider_id}/{model}] Server error {resp.status_code}")
    if resp.status_code != 200: raise RuntimeError(f"[{provider_id}/{model}] HTTP {resp.status_code}: {resp.text[:200]}")
    _mark_key_ok(key)
    return resp.json()["choices"][0]["message"]["content"]

# ── Gemini-specific call ──────────────────────────────────────────
def _call_gemini(provider_id, messages, model, max_tokens, temperature):
    key = _next_key(provider_id)
    if not key: raise RuntimeError("[gemini] No healthy keys")
    url = f"{PROVIDERS['gemini']['base_url']}/{model}:generateContent?key={key}"
    parts = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            parts.append({"text": content})
        elif isinstance(content, list):
            for block in content:
                if block["type"] == "text":
                    parts.append({"text": block["text"]})
                elif block["type"] == "image_url":
                    data_uri = block["image_url"]["url"]
                    if data_uri.startswith("data:"):
                        mime, b64 = data_uri.split(";base64,")
                        mime = mime.split(":")[1]
                        parts.append({"inline_data": {"mime_type": mime, "data": b64}})
    payload = {
        "contents": [{"role":"user","parts":parts}],
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}
    }
    resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
    if resp.status_code == 429: _mark_key_fail(key); raise RuntimeError("[gemini] Rate-limited")
    if resp.status_code == 403: _mark_key_fail(key); raise RuntimeError("[gemini] Auth failed")
    if resp.status_code >= 500: raise RuntimeError(f"[gemini] Server error {resp.status_code}")
    if resp.status_code != 200: raise RuntimeError(f"[gemini] HTTP {resp.status_code}: {resp.text[:200]}")
    _mark_key_ok(key)
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        reason = data.get("promptFeedback", {}).get("blockReason", "unknown")
        raise RuntimeError(f"[gemini] Response blocked by safety filter: {reason}")
    candidate = candidates[0]
    finish = candidate.get("finishReason", "")
    if finish == "SAFETY":
        raise RuntimeError("[gemini] Response blocked: SAFETY finish reason")
    parts = candidate.get("content", {}).get("parts", [])
    if not parts:
        raise RuntimeError("[gemini] Empty response parts")
    return parts[0]["text"]

# ── Master LLM router ─────────────────────────────────────────────
def llm_call(messages, max_tokens=1000, temperature=0.3, vision=False, preferred_provider=None):
    _stats["total_calls"] += 1
    model_key  = "vision_models" if vision else "text_models"
    last_error = "No providers configured"

    order = PROVIDER_ORDER
    if preferred_provider and preferred_provider != "Auto" and preferred_provider in PROVIDERS:
        order = [preferred_provider] + [p for p in PROVIDER_ORDER if p != preferred_provider]

    for provider_id in order:
        p = PROVIDERS[provider_id]
        if not p["enabled"] or not p["keys"]: continue
        models = p[model_key]
        if not models: continue

        for model in models:
            max_attempts = max(1, len(p["keys"]))
            for _ in range(max_attempts):
                try:
                    log.info(f"Trying [{provider_id}] {model}")
                    if p["type"] == "gemini":
                        result = _call_gemini(provider_id, messages, model, max_tokens, temperature)
                    else:
                        result = _call_openai(provider_id, messages, model, max_tokens, temperature)
                    _stats["provider_hits"][provider_id] += 1
                    log.info(f"✓ [{provider_id}] {model}")
                    return result, provider_id, model
                except RuntimeError as e:
                    last_error = str(e)
                    log.warning(f"✗ {e}")
                    _stats["provider_fails"][provider_id] += 1
                    if "Rate-limited" in str(e) or "Auth failed" in str(e):
                        _stats["key_rotations"] += 1; continue
                    break
                except Exception as e:
                    last_error = str(e)
                    log.error(f"Unexpected [{provider_id}] {model}: {e}"); break
            _stats["model_fallbacks"] += 1

        _stats["provider_fallbacks"] += 1
        log.warning(f"All models exhausted for [{provider_id}]")

    raise RuntimeError(f"All providers failed. Last: {last_error}")

# ══════════════════════════════════════════════════════════════════
#  PLATFORM DEFINITIONS
# ══════════════════════════════════════════════════════════════════
PLATFORMS = {
    "Generic":  {"title_len":150,"bullets":6,"desc_words":"150-200","note":"Write a comprehensive, detailed listing suitable for any e-commerce platform."},
    "Amazon":   {"title_len":200,"bullets":5,"desc_words":"200-250","note":"Amazon listing: front-load keywords in title. Each bullet must start with a CAPITALIZED benefit phrase. Description should be rich with specs and use-case scenarios."},
    "Flipkart": {"title_len":100,"bullets":5,"desc_words":"150-180","note":"Flipkart listing: highlight value-for-money. Include specs. Indian market context preferred."},
    "Shopify":  {"title_len":70, "bullets":5,"desc_words":"150-200","note":"Shopify listing: storytelling tone. Focus on lifestyle and emotional benefits. SEO-optimized."},
    "Meesho":   {"title_len":80, "bullets":4,"desc_words":"100-130","note":"Meesho listing: simple clear language. Emphasize price value. Relatable everyday tone."},
}

# ══════════════════════════════════════════════════════════════════
#  IMAGE HELPERS
# ══════════════════════════════════════════════════════════════════
def pil_to_base64(image):
    w,h = image.size
    if max(w,h) > 1024:
        ratio = 1024/max(w,h)
        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        image = image.resize((int(w*ratio),int(h*ratio)), resample)
    buf = io.BytesIO(); image.save(buf,format="JPEG",quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def check_image_quality(image):
    warnings = []; w,h = image.size
    if w<300 or h<300: warnings.append("Image resolution is very low — results may be inaccurate.")
    arr = np.array(image.convert("L"))
    if arr.mean()<50:    warnings.append("Image is very dark — details may be missed.")
    elif arr.mean()>230: warnings.append("Image is overexposed — some text may be washed out.")
    if arr.std()<20:     warnings.append("Very low contrast — consider a better-lit photo.")
    return warnings

def analyze_image_with_vision(image, provider=None):
    b64 = pil_to_base64(image)
    messages = [{"role":"user","content":[
        {"type":"image_url","image_url":{"url":f"data:image/jpeg;base64,{b64}"}},
        {"type":"text","text":"""You are a product analyst. Analyze this image with maximum detail.
Extract: 1.PRODUCT TYPE 2.BRAND 3.FULL PRODUCT NAME 4.COLORS (specific shades)
5.MATERIALS & BUILD 6.DIMENSIONS/SIZE 7.DESIGN STYLE 8.ALL VISIBLE TEXT
9.TECHNICAL FEATURES 10.CONDITION & FINISH 11.UNIQUE SELLING POINTS
12.TARGET USE CASE 13.ACCESSORIES INCLUDED 14.COMPARABLE PRODUCTS
Be exhaustive — every detail matters for generating an accurate product listing."""}
    ]}]
    result, prov_used, model = llm_call(messages, max_tokens=900, temperature=0.1, vision=True, preferred_provider=provider)
    return result

def preprocess_for_ocr(arr, mode):
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if mode=="sharp":
        gray = cv2.GaussianBlur(gray,(3,3),0); _,t=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); return t
    elif mode=="adaptive":
        return cv2.adaptiveThreshold(cv2.equalizeHist(gray),255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,11,2)
    elif mode=="upscaled":
        h,w=gray.shape; gray=cv2.resize(gray,(int(w*2),int(h*2)),interpolation=cv2.INTER_CUBIC)
        _,t=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); return t
    elif mode=="contrast":
        clahe=cv2.createCLAHE(clipLimit=3.0,tileGridSize=(8,8)); e=clahe.apply(gray)
        _,t=cv2.threshold(e,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); return t
    return gray

def multi_pass_ocr(image):
    arr = np.array(image); results = []
    for mode,cfg in [("sharp","--psm 6 --oem 3"),("adaptive","--psm 6 --oem 3"),("upscaled","--psm 6 --oem 3"),("contrast","--psm 11 --oem 3")]:
        try:
            text = pytesseract.image_to_string(preprocess_for_ocr(arr.copy(),mode),config=cfg).strip()
            results.append((len([w for w in text.split() if len(w)>2]),text))
        except: continue
    if not results: return "No text detected"
    results.sort(key=lambda x:x[0],reverse=True)
    best = results[0][1]
    return best if len(best.strip())>3 else "No readable text found"

def extract_section(text, key, end_keys):
    start = text.find(f"{key}:")
    if start==-1: return ""
    start += len(f"{key}:"); end = len(text)
    for ek in end_keys:
        pos = text.find(f"{ek}:",start)
        if pos!=-1 and pos<end: end=pos
    return text[start:end].strip()

# ══════════════════════════════════════════════════════════════════
#  LISTING GENERATOR
# ══════════════════════════════════════════════════════════════════
def generate_listing(vision, ocr, category, platform, language, provider=None, custom_prompt=""):
    p = PLATFORMS.get(platform, PLATFORMS["Generic"])
    lang_note = f"\n⚠️ Write the COMPLETE listing in {language} language." if language!="English" else ""
    cat_hint  = f"\nConfirmed Product Category: {category}" if category!="Auto-detect" else ""
    bullet_template = "\n".join([f"- [Feature {i+1}: Specific detail]" for i in range(p["bullets"])])
    user_hint = f"\n\n=== CUSTOM USER INSTRUCTIONS ===\n{custom_prompt}" if custom_prompt else ""
    prompt = f"""You are a world-class e-commerce copywriter with deep expertise in {platform} listings.{lang_note}

=== PRODUCT INTELLIGENCE ===
VISION ANALYSIS:
{vision}
OCR TEXT:
{ocr}{cat_hint}

=== PLATFORM: {platform.upper()} ===
{p['note']}
Constraints: Title ≤{p['title_len']} chars | Exactly {p['bullets']} features | Description {p['desc_words']} words

=== WRITING RULES ===
1. TITLE: brand + model/variant + key differentiator + color/material
2. FEATURES: each bullet must contain one specific detail from image (color, material, measurement, tech name)
3. DESCRIPTION: 3 paragraphs — identity, technical excellence, experience & lifestyle
4. No placeholder text. No generic phrases without specifics.{user_hint}

=== OUTPUT FORMAT ===
PRODUCT_TITLE: [title]

KEY_FEATURES:
{bullet_template}

PRODUCT_DESCRIPTION:
[Para 1 — identity]

[Para 2 — technical]

[Para 3 — experience]

TARGET_AUDIENCE: [2 sentences]

SEARCH_TAGS: [8-12 comma-separated SEO keywords]"""

    messages = [{"role":"user","content":prompt}]
    raw, prov_used, model = llm_call(messages, max_tokens=1200, temperature=0.35, preferred_provider=provider)
    keys = ["PRODUCT_TITLE","KEY_FEATURES","PRODUCT_DESCRIPTION","TARGET_AUDIENCE","SEARCH_TAGS"]
    return {
        "title":       extract_section(raw,"PRODUCT_TITLE",      keys[1:]),
        "features":    extract_section(raw,"KEY_FEATURES",        keys[2:]),
        "description": extract_section(raw,"PRODUCT_DESCRIPTION", keys[3:]),
        "audience":    extract_section(raw,"TARGET_AUDIENCE",     keys[4:]),
        "tags":        extract_section(raw,"SEARCH_TAGS",[]),
        "raw":raw, "_provider":prov_used, "_model":model,
    }

def score_listing(raw, provider=None):
    try:
        result,_,_ = llm_call([{"role":"user","content":f"Rate this e-commerce listing. Return ONLY valid JSON, no markdown.\n{raw}\nReturn:{{\"clarity\":<1-10>,\"accuracy\":<1-10>,\"seo\":<1-10>,\"clarity_reason\":\"<short>\",\"accuracy_reason\":\"<short>\",\"seo_reason\":\"<short>\",\"overall_tip\":\"<one tip>\"}}"}], max_tokens=300, temperature=0.1, preferred_provider=provider)
        return parse_llm_json(result)
    except:
        return {"clarity":0,"accuracy":0,"seo":0,"clarity_reason":"","accuracy_reason":"","seo_reason":"","overall_tip":""}

def regenerate_section_fn(section, current, vision, platform, language, provider=None):
    lang_note = f"Write in {language}." if language!="English" else ""
    prompt = f"""You are an expert {platform} copywriter. Rewrite the {section} to be more specific, detailed and compelling.
Use concrete details. No generic phrases.{lang_note}
Current {section}: {current}
Full product context: {vision}
Return ONLY the improved {section}. No labels, no preamble."""
    result,_,_ = llm_call([{"role":"user","content":prompt}], max_tokens=500, temperature=0.4, preferred_provider=provider)
    return result.strip()

# ══════════════════════════════════════════════════════════════════
#  COMPARISON ENGINE
# ══════════════════════════════════════════════════════════════════
def search_product_serpapi(query):
    if not SERPAPI_KEY: return []
    try:
        r = requests.get("https://serpapi.com/search",
            params={"engine":"google_shopping","q":query,"api_key":SERPAPI_KEY,"num":8,"gl":"in","hl":"en"},timeout=12)
        r.raise_for_status()
        return [{"title":i.get("title",""),"price":i.get("price","N/A"),"source":i.get("source",""),
                 "rating":i.get("rating",None),"reviews":i.get("reviews",None),
                 "link":i.get("product_link") or i.get("link",""),"thumbnail":i.get("thumbnail","")}
                for i in r.json().get("shopping_results",[])[:6]]
    except: return []

def build_comparison_query(vision_text, ocr_text, provider=None):
    try:
        result,_,_ = llm_call([{"role":"user","content":f"Extract best e-commerce search query for this product. ONLY the query, max 6 words, no quotes.\nVision: {vision_text[:400]}\nOCR: {ocr_text[:200]}\nQuery:"}], max_tokens=30, temperature=0.1, preferred_provider=provider)
        return result.strip().strip('"').strip("'")
    except: return ""

# ══════════════════════════════════════════════════════════════════
#  BUG FIX: compare_products_with_ai
#  The old code passed the result directly to parse_llm_json which
#  could fail when the LLM wraps output in markdown fences.
#  Added defensive fallback so the comparison never surfaces a raw
#  Python exception to the frontend.
# ══════════════════════════════════════════════════════════════════
def compare_products_with_ai(product_name, search_results, provider=None):
    if not search_results:
        return {
            "recommendation": "No live results. Add SerpAPI key for real prices.",
            "best_deal": None,
            "platform_breakdown": [],
            "price_range": {"lowest": "—", "highest": "—", "average": "—"},
        }

    results_text = "\n".join([
        f"{i+1}. {r['title']} | {r['price']} | {r['source']} | ⭐{r.get('rating','?')} ({r.get('reviews','?')} reviews)"
        for i, r in enumerate(search_results)
    ])

    prompt = f"""You are a shopping assistant analyzing results for "{product_name}".
Analyze these search results and return ONLY a valid JSON object with NO markdown fences, no preamble:

{results_text}

Return this exact JSON structure:
{{
  "best_deal": {{"title": "", "price": "", "store": "", "reason": ""}},
  "price_range": {{"lowest": "", "highest": "", "average": ""}},
  "platform_breakdown": [
    {{"platform": "", "price": "", "rating": "", "verdict": "Good Deal"}}
  ],
  "recommendation": "",
  "watch_out": ""
}}"""

    try:
        result, _, _ = llm_call(
            [{"role": "user", "content": prompt}],
            max_tokens=700,
            temperature=0.2,
            preferred_provider=provider
        )
        parsed = parse_llm_json(result)

        # Defensive: ensure expected keys exist
        parsed.setdefault("best_deal", None)
        parsed.setdefault("price_range", {"lowest": "—", "highest": "—", "average": "—"})
        parsed.setdefault("platform_breakdown", [])
        parsed.setdefault("recommendation", "")
        parsed.setdefault("watch_out", "")

        # Normalise platform_breakdown — must be a list of dicts
        pb = parsed.get("platform_breakdown", [])
        if not isinstance(pb, list):
            parsed["platform_breakdown"] = []
        else:
            cleaned = []
            for item in pb:
                if isinstance(item, dict):
                    item.setdefault("platform", "")
                    item.setdefault("price", "—")
                    item.setdefault("rating", "—")
                    item.setdefault("verdict", "—")
                    cleaned.append(item)
            parsed["platform_breakdown"] = cleaned

        return parsed

    except Exception as e:
        log.error(f"compare_products_with_ai error: {e}")
        # Graceful fallback: surface the real prices we have from SerpAPI
        breakdown = [
            {"platform": r.get("source", "Unknown"), "price": r.get("price", "—"),
             "rating": str(r.get("rating", "—")), "verdict": "Check live"}
            for r in search_results
        ]
        prices = [r.get("price", "") for r in search_results if r.get("price") and r.get("price") != "N/A"]
        return {
            "best_deal": None,
            "price_range": {"lowest": prices[0] if prices else "—", "highest": prices[-1] if prices else "—", "average": "—"},
            "platform_breakdown": breakdown,
            "recommendation": f"AI comparison unavailable ({e}). Live search results shown above.",
            "watch_out": "",
        }

# ══════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════
@app.route("/api/local_ip")
def get_local_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return jsonify({"ip": ip})

@app.route("/phone")
def phone_cam_page():
    session_id = request.args.get("session", "")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Upload Photo - Smart Content Writer</title>
<style>
body {{ font-family: sans-serif; background: #050508; color: #e8e8f0; text-align: center; padding: 40px 20px; margin: 0; }}
.btn {{ display: inline-flex; align-items: center; justify-content: center; padding: 18px 30px; background: #00f0ff; color: #050508; font-weight: bold; border-radius: 12px; text-decoration: none; font-size: 18px; margin-top: 30px; border:none; cursor:pointer; width:100%; box-sizing:border-box; box-shadow: 0 8px 24px rgba(0,240,255,0.2); transition: transform 0.2s; }}
.btn:active {{ transform: scale(0.96); }}
#fileInput {{ display: none; }}
h2 {{ font-size: 24px; margin-bottom: 10px; }}
p {{ color: #9898b0; font-size: 15px; margin-bottom: 30px; }}
#status {{ margin-top: 30px; font-size: 16px; padding: 15px; border-radius: 8px; display: none; }}
.success {{ background: rgba(102,187,106,0.1); border: 1px solid rgba(102,187,106,0.3); color: #66bb6a; }}
.error {{ background: rgba(239,83,80,0.1); border: 1px solid rgba(239,83,80,0.3); color: #ef5350; }}
.brand-icon {{ width: 48px; height: 48px; background: #00f0ff; border-radius: 12px; display: inline-flex; align-items: center; justify-content: center; margin-bottom: 20px; }}
</style>
</head>
<body>
  <div class="brand-icon">
    <svg viewBox="0 0 22 22" fill="none" width="28" height="28"><path d="M4 18L8 14L16 6L18 8L10 16L4 18Z" fill="#050508"/><path d="M16 6L18 4C18.8 3.2 20 3.2 20.8 4L18 6.8L16 6Z" fill="#050508"/></svg>
  </div>
  <h2>Smart Content Writer</h2>
  <p>Take a photo or upload an image from your phone to send it to your computer.</p>
  <input type="file" id="fileInput" accept="image/*" capture="environment" onchange="upload()">
  <label for="fileInput" class="btn">📸 Capture Photo</label>
  <div id="status"></div>
  <script>
    function upload() {{
      const file = document.getElementById('fileInput').files[0];
      if(!file) return;
      const st = document.getElementById('status');
      st.style.display = 'block'; st.className = ''; st.textContent = '⏳ Uploading to desktop...';
      const fd = new FormData(); fd.append('image', file);
      fetch('/api/phone/upload?session={session_id}', {{ method: 'POST', body: fd }})
      .then(r => r.json())
      .then(d => {{
        if(d.success) {{ st.className = 'success'; st.textContent = '✅ Photo sent successfully! You can look at your computer now.'; }}
        else {{ st.className = 'error'; st.textContent = '❌ Error: ' + d.error; }}
      }}).catch(e => {{ st.className = 'error'; st.textContent = '❌ Upload failed: ' + e.message; }});
    }}
  </script>
</body>
</html>"""

@app.route("/api/phone/upload", methods=["POST"])
def api_phone_upload():
    session_id = request.args.get("session")
    file = request.files.get("image")
    if not session_id or not file: return jsonify({"error":"Invalid request"}), 400
    try:
        image = Image.open(file.stream).convert("RGB")
        b64 = pil_to_base64(image)
        _phone_sessions[session_id] = {"status": "done", "image": b64}
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/phone/poll")
def api_phone_poll():
    session_id = request.args.get("session")
    data = _phone_sessions.get(session_id)
    if not data: return jsonify({"status": "waiting"})
    if data["status"] == "done":
        img = data["image"]
        del _phone_sessions[session_id]
        return jsonify({"status": "done", "image": img})
    return jsonify({"status": "waiting"})

@app.route("/")
def index():
    if not os.path.exists(os.path.join("static", "index.html")):
        return """
        <div style="font-family: sans-serif; text-align: center; margin-top: 50px;">
            <h2>Backend is running successfully! 🚀</h2>
            <p>No <code>index.html</code> was found in the <code>static</code> folder.</p>
            <p>Check <a href="/api/status">/api/status</a> to see API status.</p>
        </div>
        """
    return send_from_directory("static","index.html")

@app.route("/api/status")
def api_status():
    provider_status = {}
    for pid,pdata in PROVIDERS.items():
        keys = pdata["keys"]; healthy = sum(1 for k in keys if _is_key_healthy(k))
        provider_status[pid] = {"name":pdata["name"],"enabled":pdata["enabled"],"total_keys":len(keys),"healthy_keys":healthy,"text_models":pdata["text_models"],"vision_models":pdata["vision_models"]}
    return jsonify({"providers":provider_status,"stats":_stats,"key_health":{f"...{k[-8:]}":v for k,v in _key_health.items()}})

@app.route("/api/generate", methods=["POST"])
def api_generate():
    try:
        file = request.files.get("image")
        if not file: return jsonify({"error":"No image provided."}),400
        platform = request.form.get("platform","Generic"); language = request.form.get("language","English"); category = request.form.get("category","Auto-detect")
        pref = request.form.get("provider","Auto")
        custom_prompt = request.form.get("custom_prompt","").strip()
        try: image = Image.open(file.stream).convert("RGB")
        except: return jsonify({"error":"Could not read image."}),400
        warnings = check_image_quality(image)
        try: vision = analyze_image_with_vision(image, provider=pref)
        except Exception as e: return jsonify({"error":f"Vision AI failed: {e}"}),500
        try: ocr = multi_pass_ocr(image)
        except: ocr = "OCR unavailable"
        try: listing = generate_listing(vision,ocr,category,platform,language, provider=pref, custom_prompt=custom_prompt)
        except Exception as e: return jsonify({"error":f"Generation failed: {e}"}),500
        try: scores = score_listing(listing["raw"], provider=pref)
        except: scores = {"clarity":0,"accuracy":0,"seo":0,"clarity_reason":"","accuracy_reason":"","seo_reason":"","overall_tip":""}
        # ── Persist to database ──────────────────────────────────────
        db_save_listing(
            listing=listing, scores=scores, vision=vision, ocr=ocr,
            platform=platform, language=language, category=category,
            image_name=file.filename,
            provider=listing.get("_provider",""),
            model=listing.get("_model",""),
        )
        return jsonify({"listing":listing,"scores":scores,"vision":vision,"ocr":ocr,"warnings":warnings,"platform":platform,"language":language,"_provider":listing.get("_provider"),"_model":listing.get("_model")})
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/regenerate", methods=["POST"])
def api_regenerate():
    try:
        d = request.json or {}
        return jsonify({"result":regenerate_section_fn(d.get("section",""),d.get("current",""),d.get("vision",""),d.get("platform","Generic"),d.get("language","English"), d.get("provider","Auto"))})
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/compare", methods=["POST"])
def api_compare():
    try:
        d = request.json or {}; vision = d.get("vision",""); ocr = d.get("ocr","")
        pref = d.get("provider","Auto")
        query = d.get("product_name","").strip() or build_comparison_query(vision,ocr, provider=pref)
        if not query: return jsonify({"error":"Could not extract product name."}),400
        results = search_product_serpapi(query)
        if not results and not SERPAPI_KEY:
            try:
                result,_,_ = llm_call([{"role":"user","content":f"""Shopping assistant. For "{query}" provide realistic Indian e-commerce price estimates. Return ONLY a JSON object with NO markdown fences:\n{{"best_deal":{{"title":"{query}","price":"Check live","store":"Amazon.in","reason":"Generally competitive"}},"price_range":{{"lowest":"Varies","highest":"Varies","average":"Check platforms"}},"platform_breakdown":[{{"platform":"Amazon.in","price":"Check live","rating":"4+","verdict":"Good Deal"}},{{"platform":"Flipkart","price":"Check live","rating":"4+","verdict":"Fair"}},{{"platform":"Meesho","price":"Check live","rating":"3.5+","verdict":"Fair"}}],"recommendation":"Live prices unavailable. Add SERPAPI_KEY for real-time data.","watch_out":"Add SERPAPI_KEY for real prices."}}"""}], max_tokens=400, temperature=0.2, preferred_provider=pref)
                sim = parse_llm_json(result)
                return jsonify({**sim,"results":[],"query":query,"simulated":True,"serpapi_active":False})
            except Exception as e:
                # Even simulated fallback failed — return a safe static response
                return jsonify({
                    "best_deal": None,
                    "price_range": {"lowest": "—", "highest": "—", "average": "—"},
                    "platform_breakdown": [
                        {"platform": "Amazon.in",  "price": "Check live", "rating": "—", "verdict": "Check live"},
                        {"platform": "Flipkart",   "price": "Check live", "rating": "—", "verdict": "Check live"},
                        {"platform": "Meesho",     "price": "Check live", "rating": "—", "verdict": "Check live"},
                    ],
                    "recommendation": f"Add a SERPAPI_KEY for live prices. ({e})",
                    "watch_out": "",
                    "results": [], "query": query, "simulated": True, "serpapi_active": False
                })
        comparison = compare_products_with_ai(query, results, provider=pref)
        return jsonify({**comparison,"results":results,"query":query,"simulated":False,"serpapi_active":bool(SERPAPI_KEY)})
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/bulk", methods=["POST"])
def api_bulk():
    try:
        files = request.files.getlist("images")
        if not files: return jsonify({"error":"No images"}),400
        platform = request.form.get("platform","Generic"); language = request.form.get("language","English"); category = request.form.get("category","Auto-detect")
        pref = request.form.get("provider","Auto")
        results = []
        
        def _process_file(file_bytes, filename):
            try:
                image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
                vision = analyze_image_with_vision(image, provider=pref)
                ocr = multi_pass_ocr(image)
                listing = generate_listing(vision, ocr, category, platform, language, provider=pref)
                listing.update({"image_name": filename, "platform": platform, "language": language})
                return {"success": True, "name": filename, "listing": listing}
            except Exception as e: return {"success": False, "name": filename, "error": str(e)}

        file_data = [(f.read(), f.filename) for f in files[:10]]
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(_process_file, data, name) for data, name in file_data]
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
        return jsonify({"results":results})
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/arduino/scan", methods=["POST"])
def arduino_scan():
    import concurrent.futures, socket, re

    data = request.get_json(silent=True) or {}
    subnet = data.get("subnet", "").strip()

    if not subnet or not re.match(r'^\d{1,3}\.\d{1,3}\.\d{1,3}$', subnet):
        subnet = "192.168.1"

    def probe(n):
        ip = f"{subnet}.{n}"
        try:
            r = requests.get(f"http://{ip}/capture", timeout=0.6, stream=True)
            r.close()
            return ip
        except Exception:
            return None

    priority = [1, 4, 2, 100, 101, 50, 10, 20, 150, 200, 254]
    rest = [i for i in range(1, 255) if i not in priority]
    all_ips = priority + rest

    found = None
    WORKERS = 30

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(probe, n): n for n in all_ips}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result:
                found = result
                for f in futures:
                    f.cancel()
                break

    if found:
        return jsonify({"found": True, "ip": found})
    else:
        return jsonify({"found": False, "ip": None})

@app.route("/api/history")
def api_history():
    platform = request.args.get("platform", "All")
    limit    = min(int(request.args.get("limit", 50)), 200)
    
    history  = db_get_history(limit=limit, platform=platform)

    # If accessed via a web browser, return a styled HTML table
    if "text/html" in request.headers.get("Accept", ""):
        html_content = '''<!DOCTYPE html>
<html>
<head>
    <title>Database History</title>
    <style>
        body { font-family: sans-serif; background: #050508; color: #e8e8f0; padding: 20px; }
        h2 { color: #00f0ff; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; background: #0f0f14; }
        th, td { border: 1px solid #2a2a3b; padding: 10px; text-align: left; font-size: 13px; vertical-align: top; }
        th { background: #1a1a24; color: #00ff66; text-transform: uppercase; font-size: 11px; letter-spacing: 0.1em; }
        tr:hover { background: #1a1a24; }
        .scroll-box { max-height: 100px; overflow-y: auto; white-space: pre-wrap; font-family: monospace; font-size: 11px; color: #9898b0; }
        .scroll-box::-webkit-scrollbar { width: 4px; }
        .scroll-box::-webkit-scrollbar-thumb { background: #3d3d52; }
        .del-btn { background: rgba(255,51,102,0.1); border: 1px solid rgba(255,51,102,0.4); color: #ff3366; border-radius: 4px; padding: 4px 8px; cursor: pointer; transition: 0.2s; }
        .del-btn:hover { background: #ff3366; color: #fff; }
    </style>
    <script>
        function delRec(id) {
            if(confirm('Delete record ID ' + id + '?')) {
                fetch('/api/history/' + id, {method: 'DELETE'}).then(r => location.reload());
            }
        }
    </script>
</head>
<body>
    <h2>Database Records (listings.db)</h2>
    <table>
        <tr><th style="width:40px">ID</th><th style="width:140px">Timestamp</th><th style="width:100px">Platform</th><th style="width:180px">Title</th><th>Description</th><th>Vision Analysis</th><th style="width:60px">Actions</th></tr>
'''
        for r in history:
            desc = str(r.get('description', '')).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            vis = str(r.get('vision', '')).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            title = str(r.get('title', '')).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            html_content += f'''<tr><td>{r.get('id')}</td><td>{r.get('ts')}</td><td>{r.get('platform')}<br><span style="color:#fbbf24;font-size:11px">{r.get('provider')}</span></td><td><strong>{title}</strong></td><td><div class="scroll-box">{desc}</div></td><td><div class="scroll-box">{vis}</div></td><td><button class="del-btn" onclick="delRec({r.get('id')})">Delete</button></td></tr>'''
            
        html_content += "</table></body></html>"
        return html_content

    # Fallback for API clients: return pretty-printed JSON
    return app.response_class(
        response=json.dumps({"history": history}, indent=4),
        status=200,
        mimetype='application/json'
    )

@app.route("/api/history/<int:listing_id>", methods=["DELETE"])
def api_history_delete(listing_id):
    ok = db_delete_listing(listing_id)
    return jsonify({"success": ok})

@app.route("/api/db/stats")
def api_db_stats():
    return jsonify(db_get_stats())

if __name__ == "__main__":
    import sys
    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        try: sys.stdout.reconfigure(encoding='utf-8')
        except: pass

    os.makedirs("static", exist_ok=True)
    print("🚀 Smart Content Writer v6 - Groq + Cerebras + OpenRouter + Together + Gemini")
    print("-" * 65)
    for pid in PROVIDER_ORDER:
        p = PROVIDERS[pid]; s = "[OK]" if p["enabled"] else "[NO]"
        models_count = len(p["text_models"])
        print(f"  {s} {p['name']:18} - {len(p['keys'])} key(s) | {models_count} text models | {len(p['vision_models'])} vision models")
    print("-" * 65)
    print("  Keys: GROQ_API_KEYS (comma-sep) | GEMINI_API_KEY | CEREBRAS_API_KEY")
    print("        OPENROUTER_API_KEY | TOGETHER_API_KEY | SERPAPI_KEY")
    print("  Status: http://127.0.0.1:8080/api/status")
    print("-" * 65)
    app.run(host="0.0.0.0", debug=True, port=8080)