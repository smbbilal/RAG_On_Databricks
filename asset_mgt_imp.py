# Databricks notebook source
# MAGIC %pip install pypdf databricks-vectorsearch databricks-sdk mlflow sentence-transformers
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# ── Unity Catalog identifiers ──────────────────────────
CATALOG = "learning"          # your catalog  (default catalog in Free Edition)
SCHEMA  = "rag"      # will be auto-created
VOLUME  = "aum_reports"      # will be auto-created
REPORT_DIR = "pdf_reports"

# ── Derived names (no need to change) ──────────────────
CHUNK_TABLE = f"{CATALOG}.{SCHEMA}.aum_embeddings"
VS_ENDPOINT = "rag_vs_endpoint"
VS_INDEX    = f"{CATALOG}.{SCHEMA}.aum_embeddings_index"

# ── Embedding model (local/offline) ────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"                       # 384-dim embeddings, runs locally

# ── LLM model (Databricks Foundation Model) ────────────
LLM_MODEL   = "databricks-meta-llama-3-3-70b-instruct"    # generation

# ── Volume path where PDFs live ────────────────────────
PDF_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/{REPORT_DIR}"

# ── Chunking settings ──────────────────────────────────
CHUNK_SIZE    = 800    # characters per chunk
CHUNK_OVERLAP = 120    # overlap between consecutive chunks
TOP_K         = 4      # chunks to retrieve per query

print("✅ Config ready")
print(f"   PDF upload path : {PDF_PATH}")
print(f"   Chunk table     : {CHUNK_TABLE}")
print(f"   Vector index    : {VS_INDEX}")
print(f"   Embedding model : {EMBED_MODEL} (local/offline)")

# COMMAND ----------

# ── CELL 3 ─ Create catalog / schema / volume ──────────────────────────────────

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME  IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

print("✅ Unity Catalog resources ready")
print()
print("━" * 55)
print("  📤  UPLOAD YOUR PDFs NOW")
print("━" * 55)
print(f"  Path: {PDF_PATH}")
print()
print("  Steps:")
print("  1. Databricks sidebar → Catalog")
print(f"  2. Navigate to: {CATALOG} → {SCHEMA} → Volumes → {VOLUME}")
print("  3. Click 'Upload to this volume'")
print("  4. Select the 3 sample PDFs, then re-run from Cell 4")
print("━" * 55)

# COMMAND ----------

# ── CELL 4 ─ Helper: workspace URL + token (auto-detected inside notebook) ─────

import os, re, uuid, time, json, requests

# These are automatically available inside a Databricks notebook
WORKSPACE_URL = spark.conf.get("spark.databricks.workspaceUrl")
TOKEN         = dbutils.notebook.entry_point \
                      .getDbutils().notebook().getContext() \
                      .apiToken().get()

HEADERS = {
    "Authorization" : f"Bearer {TOKEN}",
    "Content-Type"  : "application/json",
}

def fm_url(endpoint_name: str) -> str:
    return f"https://{WORKSPACE_URL}/serving-endpoints/{endpoint_name}/invocations"

print(f"✅ Workspace : {WORKSPACE_URL}")
print( "✅ Token     : [auto-detected]")

# COMMAND ----------

# ── CELL 5 ─ Load & chunk PDFs ─────────────────────────────────────────────────

from pypdf import PdfReader

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split a long string into overlapping windows."""
    text   = re.sub(r'\s+', ' ', text).strip()   # normalise whitespace
    chunks = []
    start  = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if len(chunk) > 60:                       # skip tiny fragments
            chunks.append(chunk)
        start += size - overlap
    return chunks

def load_pdfs(path: str):
    """Read every PDF in a Volume path → list of chunk dicts."""
    files = [f for f in os.listdir(path) if f.lower().endswith(".pdf")]
    if not files:
        raise FileNotFoundError(
            f"No PDFs found in {path}.\n"
            "Upload the sample PDFs (Cell 3 shows the path) then re-run."
        )

    records = []
    for fname in files:
        fpath = os.path.join(path, fname)
        print(f"📄 {fname}")
        reader    = PdfReader(fpath)
        full_text = " ".join(
            page.extract_text() or "" for page in reader.pages
        )
        chunks = chunk_text(full_text)
        for i, chunk in enumerate(chunks):
            records.append({
                "id"          : str(uuid.uuid4()),
                "source"      : fname,
                "chunk_index" : i,
                "text"        : chunk,
                "embedding"   : None,   # filled in Cell 6
            })
        print(f"   → {len(chunks)} chunks")

    print(f"\n✅ Total: {len(records)} chunks from {len(files)} PDF(s)")
    return records

chunks = load_pdfs(PDF_PATH)


# COMMAND ----------

# ── CELL 6 ─ Generate embeddings using local model ───────────────────────

from sentence_transformers import SentenceTransformer

print(f"⏳ Loading embedding model: {EMBED_MODEL}...")
model = SentenceTransformer(EMBED_MODEL)

print("⏳ Embedding chunks — running locally on cluster...\n")
texts = [c["text"] for c in chunks]

# Encode in batches for efficiency
batch_size = 32
embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)

for i, chunk in enumerate(chunks):
    chunk["embedding"] = embeddings[i].tolist()

EMBED_DIM = len(embeddings[0])
print(f"\n✅ Done — embedding dimension: {EMBED_DIM}")

# COMMAND ----------

# ── CELL 7 ─ Persist chunks + embeddings to a Delta table ──────────────────────

from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, ArrayType, FloatType
)

schema = StructType([
    StructField("id",          StringType(),           False),
    StructField("source",      StringType(),           True),
    StructField("chunk_index", IntegerType(),          True),
    StructField("text",        StringType(),           True),
    StructField("embedding",   ArrayType(FloatType()), True),
])

# Enable Change Data Feed — required for Vector Search Delta Sync index
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {CHUNK_TABLE} (
        id          STRING  NOT NULL,
        source      STRING,
        chunk_index INT,
        text        STRING,
        embedding   ARRAY<FLOAT>
    )
    TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")

df = spark.createDataFrame(chunks, schema=schema)
df.write.mode("overwrite").saveAsTable(CHUNK_TABLE)

saved = spark.table(CHUNK_TABLE).count()
print(f"✅ Delta table '{CHUNK_TABLE}' — {saved} rows saved")


# COMMAND ----------

# DBTITLE 1,Cell 8
# ── CELL 8 ─ Create Vector Search endpoint + index, then sync ──────────────────

from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)

# ── 8a: endpoint ───────────────────────────────────────
existing = [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]
if VS_ENDPOINT not in existing:
    print(f"⏳ Creating endpoint '{VS_ENDPOINT}' …")
    vsc.create_endpoint(name=VS_ENDPOINT, endpoint_type="STANDARD")
    # Wait until endpoint is ready
    for _ in range(30):
        state = vsc.get_endpoint(VS_ENDPOINT).get("endpoint_status", {}).get("state", "")
        if state == "ONLINE":
            break
        print(f"   state={state} — waiting 10 s …")
        time.sleep(10)
    print("✅ Endpoint ONLINE")
else:
    print(f"✅ Endpoint '{VS_ENDPOINT}' already exists")

# ── 8b: index ──────────────────────────────────────────
try:
    vsc.get_index(VS_ENDPOINT, VS_INDEX)
    print(f"✅ Index '{VS_INDEX}' already exists")
    index_exists = True
except Exception:
    index_exists = False

if not index_exists:
    print(f"⏳ Creating index '{VS_INDEX}' …")
    vsc.create_delta_sync_index(
        endpoint_name          = VS_ENDPOINT,
        index_name             = VS_INDEX,
        source_table_name      = CHUNK_TABLE,
        pipeline_type          = "TRIGGERED",       # efficient for free tier
        primary_key            = "id",
        embedding_dimension    = 384,
        embedding_vector_column= "embedding",
    )
    print("✅ Index created")

# ── 8c: wait for index to be ready ────────────────────
print("⏳ Waiting for index to be ready …")
index = vsc.get_index(VS_ENDPOINT, VS_INDEX)
pipeline_ready = False
for _ in range(60):
    index_desc = index.describe()
    ready = index_desc.get("status", {}).get("ready", False)
    state = index_desc.get("status", {}).get("detailed_state", "UNKNOWN")
    
    # For delta sync indexes, also check pipeline state if available
    pipeline_state = None
    if "delta_sync_index_spec" in index_desc:
        pipeline_state = index_desc.get("status", {}).get("pipeline_status", {}).get("state")
    
    # Index is ready when both the index itself and pipeline (if applicable) are ready
    if ready and (pipeline_state is None or pipeline_state in ["COMPLETED", "IDLE"]):
        print("✅ Index is READY")
        pipeline_ready = True
        break
    
    status_msg = f"state={state}"
    if pipeline_state:
        status_msg += f", pipeline={pipeline_state}"
    print(f"   {status_msg} — waiting 10 s …")
    time.sleep(10)
else:
    print("⚠️  Index not ready after 10 minutes — you may need to wait longer")

# ── 8d: sync (loads current Delta data into the index) ─
if pipeline_ready:
    print("⏳ Syncing index …")
    index.sync()
    print("✅ Sync complete")
else:
    print("⚠️  Skipping sync — index not ready")

# COMMAND ----------

# ── System prompt tuned for asset management ───────────────
AM_SYSTEM_PROMPT = """You are a professional financial analyst assistant at Apex Asset Management.
You answer questions based ONLY on the fund reports provided in the context below.
Your answers should be:
- Precise and data-driven, citing specific figures and percentages where available
- Structured clearly (use bullet points for lists of items)
- Attributed to the source report (e.g. "According to the Portfolio Holdings Report…")
If the answer cannot be found in the context, say: "This information is not available in the provided reports."
Do NOT speculate beyond what the reports state."""

def embed_query(text: str) -> list:
    """Embed a single query string."""
    embedding = model.encode([text], convert_to_numpy=True)[0]
    return embedding.tolist()

def retrieve(question: str, top_k: int = TOP_K) -> list:
    """Semantic search over Vector Search index."""
    q_vec  = embed_query(question)
    index  = vsc.get_index(VS_ENDPOINT, VS_INDEX)
    result = index.similarity_search(
        query_vector = q_vec,
        columns      = ["id", "text", "source", "chunk_index"],
        num_results  = top_k,
    )
    rows = result.get("result", {}).get("data_array", [])
    return [
        {
            "text"   : r[1],
            "source" : r[2].replace(".pdf","").replace("_"," ").title(),
            "chunk"  : r[3],
            "score"  : round(r[4], 4) if len(r) > 4 else None,
        }
        for r in rows
    ]

def build_prompt(question: str, hits: list) -> list:
    """Build messages list for the chat API with system + user turn."""
    context = "\n\n---\n\n".join(
        f"[From: {h['source']} | Chunk {h['chunk']}]\n{h['text']}"
        for h in hits
    )
    user_msg = f"CONTEXT FROM REPORTS:\n{context}\n\nQUESTION:\n{question}"
    return [
        {"role": "user", "content": f"{AM_SYSTEM_PROMPT}\n\n{user_msg}"}
    ]

def generate(messages: list, max_tokens: int = 1000) -> str:
    resp = requests.post(
        fm_url(LLM_MODEL),
        headers=HEADERS,
        json={
            "messages"   : messages,
            "max_tokens" : max_tokens,
            "temperature": 0.05,   # low temperature for factual financial answers
        },
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()

def ask(question: str, show_sources: bool = True) -> str:
    """
    Full RAG pipeline:
      Embed question → Retrieve chunks → Augment prompt → Generate answer
    """
    print(f"\n{'═'*65}")
    print(f"  ❓  {question}")
    print(f"{'═'*65}")

    # Retrieve
    hits    = retrieve(question)
    sources = list(dict.fromkeys(h["source"] for h in hits))
    print(f"🔍 Sources retrieved: {' | '.join(sources)}")

    # Augment + Generate
    messages = build_prompt(question, hits)
    print("🤖 Generating answer…\n")
    answer   = generate(messages)

    print(f"💬 Answer:\n{answer}")

    if show_sources and hits[0]["score"] is not None:
        print(f"\n📊 Relevance scores: {[h['score'] for h in hits]}")

    return answer

print("✅ Asset management RAG pipeline ready — run Cell 10!")


# COMMAND ----------

print("📊 Asset Management RAG — Interactive Q&A")
print("─" * 55)
print("Reports loaded:")
print("  • Portfolio Holdings Report  (holdings, allocation, trades)")
print("  • Risk & Compliance Report   (stress tests, ESG, counterparty)")
print("  • Market Outlook & Strategy  (IC views, themes, forecasts)")
print("  • Client AUM Report          (AUM, flows, fee revenue, clients)")
print("─" * 55)
print("Type 'quit' to exit.\n")

while True:
    q = input("Your question: ").strip()
    if not q:
        continue
    if q.lower() in {"quit", "exit", "q"}:
        print("Session ended.")
        break
    ask(q)
    print()