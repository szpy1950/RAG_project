# reads documents from the data folder and builds the chroma vector store

import os

# Instead of building from scratch we use the existing lib: LangChain
# https://docs.langchain.com/oss/python/langchain/overview

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import (
    DATA_DIR,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def load_documents(folder):
    # read every txt and pdf file in the folder
    docs = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.endswith(".txt"):
            docs.extend(TextLoader(path, encoding="utf-8").load())
        elif name.endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
    return docs


def split_documents(docs):
    # cut long texts into smaller chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def build_vector_store():
    # main function, called from the command line
    print("loading documents...")
    docs = load_documents(DATA_DIR)
    print(f"found {len(docs)} documents")

    chunks = split_documents(docs)
    print(f"split into {len(chunks)} chunks")

    print("computing embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("saving to chroma...")
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print("done")
    return store


if __name__ == "__main__":
    build_vector_store()
