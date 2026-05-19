# basic tests for the splitter and the prompt

from langchain_core.documents import Document

from app.ingest import split_documents
from app.rag import PROMPT


def test_split_documents_creates_multiple_chunks():
    # build a long fake document
    long_text = "word " * 500
    doc = Document(page_content=long_text, metadata={"source": "fake.txt"})

    chunks = split_documents([doc])

    # the splitter must produce more than one chunk
    assert len(chunks) > 1


def test_prompt_template_contains_context_and_question():
    # the prompt must include both pieces of text
    text = PROMPT.format(context="some context", question="some question")

    assert "some context" in text
    assert "some question" in text
