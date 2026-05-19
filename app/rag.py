# the rag pipeline, retrieves chunks then asks the llm

from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from transformers import pipeline

from app.config import CHROMA_DIR, EMBEDDING_MODEL, LLM_MODEL, TOP_K


# prompt template used to wrap the retrieved context
PROMPT = PromptTemplate.from_template(
    "Answer the question using only the context below.\n"
    "If the answer is not in the context, say you do not know.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


def load_retriever():
    # connect to the existing chroma database
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    return store.as_retriever(search_kwargs={"k": TOP_K})


def load_llm():
    # local flan-t5 wrapped for langchain
    pipe = pipeline(
        "text2text-generation",
        model=LLM_MODEL,
        max_new_tokens=256,
    )
    return HuggingFacePipeline(pipeline=pipe)


class RagPipeline:
    # holds the retriever and the llm, reuses them across calls

    def __init__(self):
        self.retriever = load_retriever()
        self.llm = load_llm()

    def ask(self, question):
        # 1. find relevant chunks
        docs = self.retriever.invoke(question)

        # 2. build the final prompt
        context = "\n\n".join(d.page_content for d in docs)
        prompt = PROMPT.format(context=context, question=question)

        # 3. ask the llm
        answer = self.llm.invoke(prompt)

        # keep the sources so the user can verify
        sources = [d.metadata.get("source", "unknown") for d in docs]
        return {"answer": str(answer).strip(), "sources": sources}
