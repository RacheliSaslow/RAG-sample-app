# 🤖 Agentic RAG - Project Researcher

[**🇬🇧 English**](#english) | [**🇮🇱 עברית**](#hebrew)

---

<a name="english"></a>

## English Version

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/downloads/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Latest-orange)](https://www.llamaindex.ai/)
[![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-green)](https://www.pinecone.io/)
[![Gradio](https://img.shields.io/badge/Gradio-WebUI-red)](https://www.gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

### 📚 Overview

**Agentic RAG - Project Researcher** is an intelligent retrieval-augmented generation (RAG) system designed to answer questions about coding projects, documentation, and technical specifications. It leverages cutting-edge AI technologies to provide accurate, source-attributed answers from your project documents.

### 🎯 Key Features

- **🔍 Smart Document Retrieval**: Efficiently searches through project documentation using semantic embeddings
- **🧠 Advanced LLM Integration**: Powered by Google Gemini for intelligent response generation
- **🎯 Multilingual Support**: Handles English, Hebrew, and other languages seamlessly
- **📊 Vector Database**: Uses Pinecone for fast, scalable vector storage and retrieval
- **💬 Chat Interface**: User-friendly Gradio-based chat UI with RTL support for Hebrew
- **📝 Source Attribution**: Every answer includes links to the source documents
- **🚀 Batch Processing**: Intelligent document processing with rate-limiting to avoid API throttling

### 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Markdown Documents (.md)                    │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│         Document Loading & Parsing (LlamaIndex)         │
│         MarkdownNodeParser + Metadata Extraction        │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│      Embedding Generation (Cohere Multilingual)         │
│         Creates semantic vectors for each chunk         │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│          Vector Storage (Pinecone CloudDB)              │
│    Enables fast similarity-based retrieval (1024dim)    │
└────────────────┬────────────────────────────────────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
┌──────────────┐  ┌──────────────────┐
│ User Query   │  │ Similarity Search│
└──────┬───────┘  └────────┬─────────┘
       │                    │
       └────────┬───────────┘
                ▼
┌─────────────────────────────────────────────────────────┐
│   RAG Pipeline (Retrieve + Synthesize with Gemini)      │
│      Combines context with LLM for response             │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│   Chat UI (Gradio) - RTL Support & Source Attribution   │
└─────────────────────────────────────────────────────────┘
```

### 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM** | Google Gemini 2.5 Flash | Natural language generation |
| **Embeddings** | Cohere Multilingual v3.0 | Semantic vector encoding |
| **Vector DB** | Pinecone Serverless | Fast similarity search |
| **Framework** | LlamaIndex | RAG pipeline orchestration |
| **UI** | Gradio | Chat interface |
| **Language** | Python 3.9+ | Core implementation |

### 🚀 Getting Started

#### Prerequisites

- Python 3.9 or higher
- API Keys for:
  - [Google Gemini](https://makersuite.google.com/app/apikey)
  - [Cohere](https://dashboard.cohere.ai/)
  - [Pinecone](https://www.pinecone.io/)

#### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/agentic-rag.git
   cd agentic-rag/agent_docs
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API Keys**
   
   Create a `.env` file in the project root:
   ```
   GOOGLE_API_KEY=your_gemini_api_key
   COHERE_API_KEY=your_cohere_api_key
   PINECONE_API_KEY=your_pinecone_api_key
   ```
   
   Or set environment variables directly in `rag_app.py`

5. **Add your documentation**
   
   Place all Markdown documentation files in the `agent_docs/` directory. The system will automatically discover and index them.

6. **Run the application**
   ```bash
   python rag_app.py
   ```
   
   The Gradio interface will launch at `http://localhost:7860`

### 📝 Documentation Structure

The system indexes all `.md` files in the directory. Recommended structure:

```
agent_docs/
├── cursor_spec.md          # System specifications
├── claude_db_changes.md    # Database documentation
├── project_guidelines.md   # Project standards
└── other_docs/
    ├── api_reference.md
    ├── architecture.md
    └── faq.md
```

### 🧠 How It Works

1. **Document Loading**: Reads all Markdown files from the directory
2. **Metadata Extraction**: Tags documents by source (Cursor, Claude, Kiro, General)
3. **Chunking**: Splits large documents into manageable chunks using MarkdownNodeParser
4. **Embedding**: Converts chunks into semantic vectors using Cohere's multilingual model
5. **Indexing**: Stores vectors in Pinecone for fast retrieval
6. **Query Processing**: 
   - User asks a question
   - System retrieves top 5 most relevant chunks
   - Gemini generates a comprehensive answer using the context
   - Response includes source attribution

### ⚙️ Configuration

Key settings in `rag_app.py`:

```python
# Embedding Model
Settings.embed_model = CohereEmbedding(
    model_name="embed-multilingual-v3.0",  # Supports 100+ languages
)

# Language Model
Settings.llm = Gemini(
    model="gemini-2.5-flash-lite",  # Fast, efficient model
)

# Query Engine
query_engine = index.as_query_engine(
    similarity_top_k=5,      # Retrieve top 5 chunks
    response_mode="compact"  # Concise responses
)
```

### 🌍 Multilingual Support

The system supports multiple languages thanks to Cohere's multilingual embeddings:
- Hebrew (עברית) - Full RTL support
- English
- French
- Spanish
- And 100+ more languages

### 📊 Performance Metrics

- **Embedding Dimension**: 1024 (Cohere v3.0)
- **Vector Database**: Pinecone Serverless (AWS US-East-1)
- **Response Mode**: Compact (optimized for conciseness)
- **Retrieval**: Top 5 most relevant chunks per query
- **Rate Limiting**: 65-second delay between API batches to respect Cohere limits

### 🔒 SSL/TLS Configuration

For networks with certificate validation (like filtered networks), the system includes custom SSL handling:

```python
# Bypasses SSL verification for development/filtered networks
cert_path = os.path.join(os.getcwd(), "netfree-ca.crt")
```

### 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **SSL Certificate Error** | Ensure `netfree-ca.crt` is in the project root |
| **Pinecone Connection Failed** | Check API key and internet connectivity |
| **No documents loaded** | Verify `.md` files are in the correct directory |
| **Slow response time** | Check Pinecone index status and API rate limits |
| **Rate limit errors** | Batch processing already includes delays, wait before retrying |

### 📈 Future Enhancements

- [ ] Add persistence and conversation history
- [ ] Implement custom document chunking strategies
- [ ] Support for other document formats (PDF, DOCX)
- [ ] Advanced filtering by document type
- [ ] Integration with GitHub for automatic documentation sync
- [ ] Analytics dashboard for query patterns
- [ ] Fine-tuned model support

### 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

### 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

### 👨‍💻 Author

Created as part of an AI/ML training program.

### 📞 Support

For issues, questions, or suggestions, please open an issue on GitHub or contact the project maintainer.

---

<a name="hebrew"></a>

## גרסה בעברית

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/downloads/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Latest-orange)](https://www.llamaindex.ai/)
[![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-green)](https://www.pinecone.io/)
[![Gradio](https://img.shields.io/badge/Gradio-WebUI-red)](https://www.gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

### 📚 סקירה כללית

**Agentic RAG - Project Researcher** היא מערכת חכמה להחזרה מסמכים מחוזקת בבינה מלאכותית (RAG) המתוכננת לענות על שאלות בנוגע לפרויקטים תכנה, תיעוד וספציפיקציות טכניות. המערכת מנצלת טכנולוגיות AI מתקדמות כדי לספק תשובות מדויקות עם ייחוס מקורות.

### 🎯 תכונות עיקריות

- **🔍 חיפוש מסמכים חכם**: חיפוש יעיל בתיעוד הפרויקט באמצעות embedding סמנטי
- **🧠 שילוב LLM מתקדם**: מופעל על ידי Google Gemini לייצור תשובות חכמות
- **🎯 תמיכה רב-לשונית**: תמיכה בעברית, אנגלית ושפות נוספות
- **📊 מסד נתונים וקטורי**: שימוש ב-Pinecone לאחסון ורטריווול מהיר וקשקל
- **💬 ממשק צ'אט**: ממשק צ'אט ידידותי המבוסס על Gradio עם תמיכה RTL לעברית
- **📝 ייחוס מקורות**: כל תשובה כוללת קישורים למסמכים המקור
- **🚀 עיבוד בקבוצות**: עיבוד חכם של מסמכים עם הגבלת קצב API

### 🏗️ ארכיטקטורה המערכת

```
┌─────────────────────────────────────────────────────────┐
│              קבצי Markdown (.md)                         │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│    טעינה וניתוח מסמכים (LlamaIndex)                    │
│    MarkdownNodeParser + חילוץ מטא-דטה                  │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│    יצירת Embeddings (Cohere Multilingual)               │
│         יצירת וקטורים סמנטיים לכל קטע                 │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│      אחסון וקטורים (Pinecone CloudDB)                   │
│  אפשרות רטריווול מהיר מבוסס דמיון (1024 ממדים)       │
└────────────────┬────────────────────────────────────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
┌──────────────┐  ┌──────────────────┐
│ שאלת משתמש  │  │ חיפוש דמיון     │
└──────┬───────┘  └────────┬─────────┘
       │                    │
       └────────┬───────────┘
                ▼
┌─────────────────────────────────────────────────────────┐
│  RAG Pipeline (Retrieve + Synthesize עם Gemini)        │
│      שילוב הקשר עם LLM ליצירת תשובה                  │
└────────────────┬────────────────────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────────────────────┐
│ ממשק צ'אט (Gradio) - תמיכה RTL וייחוס מקורות          │
└─────────────────────────────────────────────────────────┘
```

### 🛠️ סטאק טכנולוגיות

| רכיב | טכנולוגיה | תפקיד |
|------|----------|-------|
| **LLM** | Google Gemini 2.5 Flash | יצירת טקסט טבעי |
| **Embeddings** | Cohere Multilingual v3.0 | קידוד וקטורים סמנטיים |
| **מסד וקטורים** | Pinecone Serverless | חיפוש דמיון מהיר |
| **Framework** | LlamaIndex | ניהול pipeline RAG |
| **ממשק** | Gradio | ממשק צ'אט |
| **שפת תכנות** | Python 3.9+ | הקודם המרכזי |

### 🚀 תחילת העבודה

#### דרישות מקדימות

- Python 3.9 ומעלה
- מפתחות API עבור:
  - [Google Gemini](https://makersuite.google.com/app/apikey)
  - [Cohere](https://dashboard.cohere.ai/)
  - [Pinecone](https://www.pinecone.io/)

#### התקנה

1. **שיבוט המאגר**
   ```bash
   git clone https://github.com/yourusername/agentic-rag.git
   cd agentic-rag/agent_docs
   ```

2. **יצירת סביבה וירטואלית**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **התקנת תלויות**
   ```bash
   pip install -r requirements.txt
   ```

4. **הגדרת מפתחות API**
   
   צור קובץ `.env` בשורש הפרויקט:
   ```
   GOOGLE_API_KEY=your_gemini_api_key
   COHERE_API_KEY=your_cohere_api_key
   PINECONE_API_KEY=your_pinecone_api_key
   ```
   
   או הגדר משתנים סביבה ישירות ב-`rag_app.py`

5. **הוסף את התיעוד שלך**
   
   הנח את כל קבצי ה-Markdown בתיקיה `agent_docs/`. המערכת תגלה ותעדכן אותם באופן אוטומטי.

6. **הרץ את האפליקציה**
   ```bash
   python rag_app.py
   ```
   
   ממשק ה-Gradio יופעל ב-`http://localhost:7860`

### 📝 מבנה התיעוד

המערכת מיונדקסת לכל קבצי `.md` בתיקיה. מבנה מומלץ:

```
agent_docs/
├── cursor_spec.md          # ספציפיקציות המערכת
├── claude_db_changes.md    # תיעוד מסד הנתונים
├── project_guidelines.md   # תקנים של הפרויקט
└── other_docs/
    ├── api_reference.md
    ├── architecture.md
    └── faq.md
```

### 🧠 איך זה עובד

1. **טעינת מסמכים**: קריאת כל קבצי Markdown מתיקיה
2. **חילוץ מטא-דטה**: תיוג מסמכים לפי מקור (Cursor, Claude, Kiro, General)
3. **פיצול לקטעים**: חלוקת מסמכים גדולים לקטעים ניהוליים באמצעות MarkdownNodeParser
4. **Embedding**: המרת קטעים לוקטורים סמנטיים באמצעות מודל Cohere הרב-לשוני
5. **אינדקס**: אחסון וקטורים ב-Pinecone לרטריווול מהיר
6. **עיבוד שאלות**:
   - המשתמש שואל שאלה
   - המערכת מחזירה את 5 הקטעים הרלוונטיים ביותר
   - Gemini יוצר תשובה מקיפה תוך שימוש בהקשר
   - התשובה כוללת ייחוס מקורות

### ⚙️ הגדרות

הגדרות עיקריות ב-`rag_app.py`:

```python
# מודל Embeddings
Settings.embed_model = CohereEmbedding(
    model_name="embed-multilingual-v3.0",  # תמיכה ב-100+ שn# מודל שפה
Settings.llm = Gemini(
    model="gemini-2.5-flash-lite",  # מודל מהיר ויעיל
)

# מנוע שאילתות
query_engine = index.as_query_engine(
    similarity_top_k=5,      # החזר 5 קטעים מובילים
    response_mode="compact"  # תשובות תמציתיות
)
```

### 🌍 תמיכה רב-לשונית

המערכת תומכת בשפות מרובות בזכות Embeddings הרב-לשוניים של Cohere:
- עברית - תמיכה מלאה RTL
- אנגלית
- צרפתית
- ספרדית
- ועוד 100+ שפות

### 📊 מדדי ביצוע

- **ממד Embedding**: 1024 (Cohere v3.0)
- **מסד וקטורים**: Pinecone Serverless (AWS US-East-1)
- **מצב תשובה**: Compact (אופטימיזציה לתמציתיות)
- **רטריווול**: 5 קטעים רלוונטיים ביותר לכל שאלה
- **הגבלת קצב**: השהיית 65 שניות בין קבוצות API לכבוד גבולות Cohere

### 🔒 הגדרת SSL/TLS

עבור רשתות עם אימות תעודות (כמו רשתות מסוננות), המערכת כוללת טיפול SSL מותאם:

```python
# עוקף אימות SSL עבור רשתות מסוננות
cert_path = os.path.join(os.getcwd(), "netfree-ca.crt")
```

### 🐛 פתרון בעיות

| בעיה | פתרון |
|------|-------|
| **שגיאת תעודת SSL** | ודא שקובץ `netfree-ca.crt` נמצא בשורש הפרויקט |
| **חיבור Pinecone נכשל** | בדוק מפתח API וחיבור אינטרנט |
| **אף מסמך לא נטען** | ודא שקבצי `.md` נמצאים בתיקיה הנכונה |
| **זמן תשובה איטי** | בדוק סטטוס אינדקס Pinecone וגבולות קצב API |
| **שגיאות הגבלת קצב** | עיבוד בקבוצות כבר כולל השהיות, חכה לפני ניסיון חוזר |

### 📈 שיפורים עתידיים

- [ ] הוספת היסטוריית שיחות והמשכיות
- [ ] יישום אסטרטגיות פיצול מסמכים מותאמות
- [ ] תמיכה בתוכניות מסמכים נוספות (PDF, DOCX)
- [ ] סינון מתקדם לפי סוג מסמך
- [ ] שילוב עם GitHub לסנכרון תיעוד אוטומטי
- [ ] לוח מחוונים ניתוח לתבניות שאילתות
- [ ] תמיכה במודלים עם כיוונון עדין

### 📄 רישיון

פרויקט זה מורשה תחת רישיון MIT - ראה את קובץ [LICENSE](LICENSE) לפרטים.

### 🤝 תרומה

תרומות מוזמנות! אתה מוזמן להגיש issues ו-pull requests.

### 👨‍💻 מחבר

נוצר כחלק מתוכנית הכשרה AI/ML.

### 📞 תמיכה

לבעיות, שאלות או הצעות, אנא פתח issue ב-GitHub או צור קשר עם מנהל הפרויקט.

---

**⭐ אם אהבת פרויקט זה, אל תשכח להוסיף כוכב (Star)!**
