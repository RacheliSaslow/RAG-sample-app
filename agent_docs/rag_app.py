import os
import ssl
import urllib3
import httpx
import gradio as gr
import time

# ==========================================
# 1. הגדרות SSL ונטפרי (חובה בהתחלה)
# ==========================================
cert_path = os.path.join(os.getcwd(), "netfree-ca.crt")
if os.path.exists(cert_path):
    os.environ['REQUESTS_CA_BUNDLE'] = cert_path
    os.environ['SSL_CERT_FILE'] = cert_path
    ssl._create_default_https_context = ssl._create_unverified_context

os.environ["GRPC_SSL_ROOTS_FILE_PATH"] = cert_path
os.environ["REQUESTS_CA_BUNDLE"] = cert_path
os.environ["CURL_CA_BUNDLE"] = cert_path
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GRPC_SSL_VERIFY_PEER"] = "0"

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
ssl._create_default_https_context = ssl._create_unverified_context

# ==========================================
# 2. ייבוא רכיבי LlamaIndex
# ==========================================
from llama_index.core import VectorStoreIndex, Settings, SimpleDirectoryReader, StorageContext
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.cohere import CohereEmbedding # ייבוא Cohere
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

# ==========================================
# 3. הגדרת מפתחות API
# ==========================================
os.environ["PINECONE_API_KEY"] = "pcsk_4aGQNR_SsEZCiApfELk1HwTrzz5oXwtNMr1af1mavPXpBuNKGDc13zaKSovfrFsUJbB3gs"
os.environ["GOOGLE_API_KEY"] = "AIzaSyBI1eWo8PR3PeoaLI_ftS20VMA2bJVzox8"
os.environ["COHERE_API_KEY"] = "7S7z0G93Ehv3lmCEFYG4jiNcwzzJ5DvqFOOlQkZb" # <--- חובה למלא!

# ==========================================
# 4. הגדרות מודלים 
# ==========================================
unsafe_client = httpx.Client(verify=False)

Settings.node_parser = MarkdownNodeParser()

# שימוש ב-Cohere עבור ה-Embeddings (לפי דרישות הפרויקט)
Settings.embed_model = CohereEmbedding(
    cohere_api_key=os.environ["COHERE_API_KEY"],
    model_name="embed-multilingual-v3.0", # מודל מעולה שתומך באנגלית ועברית
    httpx_client=unsafe_client # שימוש בקליינט שעוקף שגיאות SSL
)

# נשארנו עם Gemini עבור יצירת הטקסט (LLM)
Settings.llm = Gemini(
    model="gemini-2.5-flash-lite",
    api_key=os.environ["GOOGLE_API_KEY"],
    transport="rest",
    http_client=unsafe_client
)

# ==========================================
# 5. פונקציית עזר ל-Metadata
# ==========================================
def get_enhanced_meta(file_path):
    fn = os.path.basename(file_path).lower()
    tool = "Cursor" if "cursor" in fn else "Claude" if "claude" in fn else "Kiro" if "kiro" in fn else "General"
    return {"file_name": os.path.basename(file_path), "tool": tool, "file_path": file_path}

# ==========================================
# 6. חיבור ל-Pinecone וטעינת נתונים
# ==========================================
print("Connecting to Pinecone...")
storage_context = None
try:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = "agentic-coding-rag-v2" # שיניתי שם כדי למנוע התנגשות עם האינדקס הישן

    if index_name not in [idx.name for idx in pc.list_indexes()]:
        pc.create_index(
            name=index_name,
            dimension=1024, # שונה ל-1024 כי זה מה ש-Cohere דורש!
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    pinecone_index = pc.Index(index_name)
    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    print("[OK] Pinecone connected successfully")
except Exception as e:
    print(f"[WARNING] Pinecone error: {e}. Using local memory instead.")
    storage_context = StorageContext.from_defaults()

# טעינת מסמכים - קורא רק קבצי MD!
print("Loading Markdown documents...")
documents = SimpleDirectoryReader(
    input_dir=".", 
    recursive=True,
    required_exts=[".md"], # קריטי: מבטיח שנקרא רק את קבצי התיעוד
    file_metadata=get_enhanced_meta
).load_data()

print(f"Loaded {len(documents)} documents. Indexing in batches...")

# ניצור אינדקס ריק בהתחלה
index = VectorStoreIndex.from_documents(
    [], 
    storage_context=storage_context
)

batch_size = 5 # מספר המסמכים שיעובדו בכל פעם

for i in range(0, len(documents), batch_size):
    batch = documents[i:i+batch_size]
    print(f"Processing batch {i//batch_size + 1} (documents {i+1} to {min(i+batch_size, len(documents))})...")
    
    # הוספת קבוצת המסמכים לאינדקס
    for doc in batch:
        index.insert(doc)
    
    # אם זה לא הבאצ' האחרון, נמתין כדי לא לחרוג ממגבלת ה-API של Cohere
    if i + batch_size < len(documents):
        print("Waiting 65 seconds to avoid Cohere rate limit...")
        time.sleep(65)

print("[OK] Indexing complete!")


# ==========================================
# 7. הגדרת מנוע השאילתות (RAG Pipeline)
# ==========================================
# במקום סוכן, אנחנו משתמשים במנוע שאילתות קלאסי שעושה Retrieve ואז Synthesize
query_engine = index.as_query_engine(
    similarity_top_k=5, # מביא את 5 החלקים הכי רלוונטיים
    response_mode="compact"
)

# ==========================================
# 8. ממשק משתמש (Gradio)
# ==========================================
async def process_query(message, history):
    try:
        # שליחת השאלה למנוע ה-RAG
        response = await query_engine.aquery(message)
        
        # בניית התשובה עם ציון המקורות (Metadata)
        final_answer = str(response) + "\n\n---\n**מקורות:**\n"
        sources = set([node.metadata.get('file_name', 'Unknown') for node in response.source_nodes])
        for source in sources:
            final_answer += f"- {source}\n"
            
        return final_answer
    except Exception as e:
        return f"שגיאה: {str(e)}"

demo = gr.ChatInterface(
    fn=process_query,
    title="🤖 Agentic RAG - Project Researcher",
    chatbot=gr.Chatbot(rtl=True),
    textbox=gr.Textbox(rtl=True, placeholder="שאלי שאלה על הפרויקט... (למשל: מה הצבע העיקרי שנבחר?)")
)

if __name__ == "__main__":
    demo.launch()



















# import os
# os.environ["GRPC_SSL_ROOTS_FILE_PATH"] = r"C:\Users\Yehuda Saslow\netfree-ca-bundle-curl.crt"
# # Netfree SSL configuration
# os.environ["REQUESTS_CA_BUNDLE"] = r"C:\Users\Yehuda Saslow\netfree-ca-bundle-curl.crt"
# os.environ["CURL_CA_BUNDLE"] = r"C:\Users\Yehuda Saslow\netfree-ca-bundle-curl.crt"
# # Suppress gRPC SSL warnings and verification
# os.environ["GRPC_VERBOSITY"] = "ERROR"
# os.environ["GOOGLE_API_USE_MTLS_ENV"] = "false"
# os.environ["GRPC_SSL_VERIFY_PEER"] = "0"
# os.environ["NODE_TLS_REJECT_UNAUTHORIZED"] = "0"

# import ssl
# import urllib3
# import asyncio
# import certifi
# import requests

# # ביטול אזהרות SSL ומעקף של בדיקת התעודות (חשוב לאינטרנט מסונן)
# urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
# ssl._create_default_https_context = ssl._create_unverified_context

# # Configure requests session with certificate
# requests.packages.urllib3.util.ssl_.DEFAULT_CIPHERS = 'DEFAULT:!aNULL:!eNULL:!MD5:!3DES:!DES:!RC4:!IDEA:!SEED:!aDSS:!SRP:!PSK'

# from llama_index.llms.gemini import Gemini
# from llama_index.core import Settings, VectorStoreIndex, SimpleDirectoryReader
# from llama_index.core.agent import AgentRunner
# # אם אתה משתמש ב-Worker ספציפי של גמיני:
# from llama_index.core.agent import FunctionCallingAgentWorker
# # Monkey-patch to disable SSL verification for gRPC
# try:
#     import grpc
#     original_ssl_creds = grpc.ssl_channel_credentials
#     def patched_ssl_creds(*args, **kwargs):
#         # Return insecure credentials to bypass SSL verification
#         return grpc.channel_credentials._insecure_channel_credentials()
#     grpc.ssl_channel_credentials = patched_ssl_creds
# except Exception as e:
#     print(f"Warning: Could not patch gRPC SSL: {e}")

# # ייבוא רכיבי LlamaIndex
# try:
#     from llama_index.core import VectorStoreIndex, Settings, SimpleDirectoryReader, StorageContext
#     from llama_index.core.node_parser import MarkdownNodeParser
#     from llama_index.core.tools import QueryEngineTool, ToolMetadata
#     from llama_index.core.agent import FunctionCallingAgentWorker
# except ImportError:
#     from llama_index import VectorStoreIndex, Settings, SimpleDirectoryReader, StorageContext
#     from llama_index.node_parser import MarkdownNodeParser
#     from llama_index.tools import QueryEngineTool, ToolMetadata
#     from llama_index.agent import FunctionCallingAgentWorker

# # ייבוא Pinecone
# from pinecone import Pinecone, ServerlessSpec

# # ייבוא Gemini (LLM + Embeddings)
# try:
#     from llama_index.llms.gemini import Gemini
#     from llama_index.embeddings.gemini import GeminiEmbedding
# except ImportError:
#     print("Warning: Gemini modules not available, will use fallback")
#     Gemini = None
#     GeminiEmbedding = None

# # ייבוא רכיבי LlamaAgents (optional)
# try:
#     from llama_agents import (
#         AgentService,
#         AgentOrchestrator,
#         ControlPlaneServer,
#         SimpleMessageQueue,
#     )
# except ImportError:
#     print("Warning: LlamaAgents not available")

# # ==========================================
# # 1. הגדרת מפתחות API 
# # ==========================================
# # שמתי מרכאות סביב המפתחות - חובה בפייתון!
# os.environ["PINECONE_API_KEY"] = "pcsk_4aGQNR_SsEZCiApfELk1HwTrzz5oXwtNMr1af1mavPXpBuNKGDc13zaKSovfrFsUJbB3gs"
# os.environ["GOOGLE_API_KEY"] = "AIzaSyBI1eWo8PR3PeoaLI_ftS20VMA2bJVzox8"

# # ==========================================
# # 2. הגדרות גלובליות (Gemini)
# # ==========================================
# Settings.node_parser = MarkdownNodeParser()

# # Wrap Gemini initialization with custom SSL context
# try:
#     # Create custom SSL context that doesn't verify certificates
#     ctx = ssl.create_default_context()
#     ctx.check_hostname = False
#     ctx.verify_mode = ssl.CERT_NONE
    
#     # מודל Embeddings של גוגל (מייצר וקטורים בגודל 768)
#     try:
#         Settings.embed_model = GeminiEmbedding(
#             model_name="models/text-embedding-004",
#             api_key=os.environ["GOOGLE_API_KEY"]
#         )
#         print("[OK] GeminiEmbedding successfully initialized")
#     except Exception as e:
#         print(f"[WARNING] Error initializing GeminiEmbedding: {e}")
#         print("Continuing with default embeddings...")
    
#     # הגדרת Gemini כ"מוח" של המערכת
#     try:
#         Settings.llm = Gemini(model="models/gemini-1.5-flash", api_key=os.environ["GOOGLE_API_KEY"])
#         print("[OK] Gemini successfully initialized")
#     except Exception as e:
#         print(f"[WARNING] Error initializing Gemini: {e}")
#         print("Continuing without Gemini LLM...")
        
# except Exception as e:
#     print(f"[WARNING] Error in SSL setup: {e}")
#     print("Continuing anyway...")

# # פונקציה להעשרת המידע (Metadata)
# def get_enhanced_meta(file_path):
#     tool_name = "Unknown"
#     if "cursor" in file_path.lower(): tool_name = "Cursor"
#     elif "claude" in file_path.lower(): tool_name = "Claude Code"
#     elif "kiro" in file_path.lower(): tool_name = "Kiro"
    
#     doc_type = "General"
#     if "spec" in file_path.lower(): doc_type = "Specification"
#     elif "task" in file_path.lower(): doc_type = "Task"
#     elif "plan" in file_path.lower(): doc_type = "Plan"

#     return {
#         "file_name": os.path.basename(file_path),
#         "tool": tool_name,
#         "doc_type": doc_type,
#         "file_path": file_path
#     }

# # ==========================================
# # 3. התחברות ל-Pinecone ואינדוקס נתונים
# # ==========================================
# print("Connecting to Pinecone...")
# try:
#     pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
#     index_name = "agentic-coding-rag"

#     # יצירת האינדקס ב-Pinecone אם הוא לא קיים (מימד 768 עבור Gemini)
#     if index_name not in pc.list_indexes().names():
#         print(f"Creating new index: {index_name}...")
#         pc.create_index(
#             name=index_name,
#             dimension=768, 
#             metric="cosine",
#             spec=ServerlessSpec(cloud="aws", region="us-east-1")
#         )

#     pinecone_index = pc.Index(index_name)
#     vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
#     storage_context = StorageContext.from_defaults(vector_store=vector_store)
#     print("[OK] Pinecone connected successfully")
# except Exception as e:
#     print(f"[WARNING] Error connecting to Pinecone: {e}")
#     print("Continuing with in-memory storage...")
#     # Use default storage context (in-memory)
#     storage_context = StorageContext.from_defaults()
#     pinecone_index = None

# # טעינת הנתונים מתיקיית agent_docs ואינדוקס לתוך Pinecone
# print("Loading files and creating index (this may take a moment)...")
# # Use current directory (.)  since we're already in agent_docs folder
# documents = SimpleDirectoryReader(
#     input_dir=".", 
#     recursive=True,
#     file_metadata=get_enhanced_meta
# ).load_data()

# index = VectorStoreIndex.from_documents(
#     documents, 
#     storage_context=storage_context
# )
# print("האינדוקס הושלם!")

# # ==========================================
# # 4. הכנת "הכלים" והקמת מערכת הסוכנים
# # ==========================================
# # יצירת מנוע שאילתות וקטורי
# vector_query_engine = index.as_query_engine(similarity_top_k=5)

# # הגדרת המנוע כ"כלי" (Tool) עבור הסוכן
# vector_tool = QueryEngineTool(
#     query_engine=vector_query_engine,
#     metadata=ToolMetadata(
#         name="semantic_project_search",
#         description="כלי זה מבצע חיפוש סמנטי במסמכי התיעוד של כלי ה-AI (Cursor, Claude וכו'). השתמש בו כדי למצוא מידע על החלטות עיצוב, שינויי מסד נתונים, הנחיות RTL, ורכיבים בעייתיים."
#     ),
# )

# # יצירת ה-Worker שמשתמש בכלים (עם Gemini)
# agent_worker = FunctionCallingAgentWorker.from_tools(
#     [vector_tool], 
#     llm=Settings.llm, 
#     verbose=True # מדפיס את חשיבת הסוכן לטרמינל
# )
# agent = agent_worker.as_agent()

# # הקמת תשתיות התקשורת של המערכת
# message_queue = SimpleMessageQueue()
# control_plane = ControlPlaneServer(
#     message_queue=message_queue,
#     orchestrator=AgentOrchestrator(llm=Settings.llm),
# )

# # הגדרת הסוכן כשירות (Service)
# agent_service = AgentService(
#     agent=agent,
#     message_queue=message_queue,
#     description="סוכן חוקר פרויקטים. תפקידו לנתח קבצי תיעוד של כלי AI ולענות על שאלות מערכתיות מורכבות.",
#     service_name="project_researcher_agent",
# )

# # ==========================================
# # 5. ממשק משתמש (Gradio)
# # ==========================================
# async def process_query(message):
#     try:
#         # הפעלת הסוכן דרך ה-Control Plane
#         task_id = await control_plane.process_request(message)
#         response = await agent.aquery(message)
#         return str(response)
#     except Exception as e:
#         return f"אירעה שגיאה במהלך עיבוד הבקשה: {str(e)}"

# def chat_interface(message, history):
#     return asyncio.run(process_query(message))

# print("מפעיל את ממשק המשתמש...")
# demo = gr.ChatInterface(
#     fn=chat_interface,
#     title="🤖 Agentic RAG - חוקר פרויקטים (Gemini)",
#     description="מערכת סוכנים חכמה החוקרת את קבצי ה-md של כלי ה-Agentic Coding שלך. שאל שאלות רוחביות על המערכת, שינויים והחלטות.",
#     chatbot=gr.Chatbot(rtl=True),
#     textbox=gr.Textbox(rtl=True, placeholder="הקליד/י שאלה כאן...")
# )

# if __name__ == "__main__":
#     demo.launch()
