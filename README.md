# 🖊️ Smart Content Writer

An AI-powered product listing generator for e-commerce platforms. Upload a product photo and get a fully written, SEO-optimized listing in seconds — including title, bullet features, description, target audience, and search tags.

---

## ✨ Features

- **📸 Image Analysis** — Uses vision AI to extract product details from photos (color, material, brand, size, etc.)
- **🔤 OCR** — Reads any text visible in the image using Tesseract
- **🛒 Multi-Platform Support** — Generates listings tailored for Amazon, Flipkart, Shopify, Meesho, or a generic format
- **🌐 Multi-Language** — Write listings in any language
- **🤖 Multi-Provider AI** — Supports Groq, Cerebras, OpenRouter, Together AI, and Google Gemini with automatic failover and key rotation
- **📊 Listing Scores** — Rates each listing on clarity, accuracy, and SEO
- **🔁 Section Regeneration** — Rewrite any individual section instantly
- **📦 Bulk Processing** — Upload up to 10 images at once
- **💾 History** — All generated listings saved to a local SQLite database
- **📱 Phone Camera** — Scan a QR code on your phone to send photos directly from your camera
- **🛍️ Price Comparison** — Optional live price comparison via SerpAPI

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/smart-content-writer.git
cd smart-content-writer
```

### 2. Install dependencies

```bash
pip install flask flask-cors pillow pytesseract opencv-python numpy requests python-dotenv
```

You also need **Tesseract OCR** installed on your system:
- **Windows:** Download from https://github.com/UB-Mannheim/tesseract/wiki
- **Linux:** `sudo apt install tesseract-ocr`
- **Mac:** `brew install tesseract`

### 3. Configure API Keys

Copy the example env file and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```env
GROQ_API_KEYS=your_key_here,another_key_here   # comma-separated for rotation
GEMINI_API_KEY=your_key_here
CEREBRAS_API_KEY=your_key_here
OPENROUTER_API_KEY=your_key_here
TOGETHER_API_KEY=your_key_here
SERPAPI_KEY=your_key_here                       # optional, for price comparison
```

You only need **at least one** AI provider key to get started. Groq offers a generous free tier.

### 4. Run the app

```bash
python app.py
```

Open your browser at: **http://localhost:8080**

---

## 📁 Project Structure

```
smart-content-writer/
├── app.py              # Flask backend — all AI logic, routes, and DB
├── static/
│   ├── index.html      # Frontend UI
│   └── logo.png        # App logo
├── .env.example        # Template for environment variables
├── .gitignore          # Excludes secrets, DB, and cache files
└── README.md
```

---

## 🔑 Getting Free API Keys

| Provider | Free Tier | Sign Up |
|---|---|---|
| **Groq** | Generous free limits | https://console.groq.com |
| **Google Gemini** | Free tier available | https://aistudio.google.com |
| **OpenRouter** | Free models available | https://openrouter.ai |
| **Together AI** | Free credits on signup | https://api.together.xyz |
| **Cerebras** | Free tier available | https://cloud.cerebras.ai |

---

## 🛡️ Security Notes

- **Never commit your `.env` file** — it's listed in `.gitignore` and will be excluded automatically
- The `listings.db` database is also excluded from git (contains your generated listings)
- Share only the source code with friends, not your personal API keys

---

## 📖 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Main UI |
| `POST` | `/api/generate` | Generate listing from image |
| `POST` | `/api/regenerate` | Rewrite a single section |
| `POST` | `/api/compare` | Price comparison |
| `POST` | `/api/bulk` | Bulk process multiple images |
| `GET` | `/api/history` | View all saved listings |
| `DELETE` | `/api/history/<id>` | Delete a listing |
| `GET` | `/api/status` | Provider health check |
| `GET` | `/api/db/stats` | Database statistics |

---

## 🧰 Tech Stack

- **Backend:** Python, Flask, Flask-CORS
- **AI:** Groq / Cerebras / OpenRouter / Together AI / Google Gemini
- **Vision & OCR:** Pillow, OpenCV, Tesseract
- **Database:** SQLite
- **Frontend:** HTML, CSS, JavaScript (in `static/`)
