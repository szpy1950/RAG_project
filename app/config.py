# settings for the whole pipeline

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"

# embedding model from huggingface
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# small local llm, easy to run on cpu
LLM_MODEL = "google/flan-t5-base"

# how documents are split
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# how many chunks we retrieve per question
TOP_K = 3
