"""
MCP server for the RAG chatbot.

Lets an MCP client such as Claude Desktop use the project as three tools:
  search_paper - returns matching passages with page numbers (Pinecone only)
  ask_paper    - runs the full chatbot and returns an answer with its source pages
  get_page     - returns text from a specific PDF page

It reuses the retriever, prompt and LLM from rag_chain.py, the module eval.py grades.
The client starts this file itself and talks to it over stdin/stdout, so never
print() here: stray output on stdout would corrupt the protocol.
"""

import os
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from langchain_community.document_loaders import PyPDFLoader

# The client may start us from any folder, so point at this project's .env directly
load_dotenv(Path(__file__).parent / ".env")

PAPER = "A Comprehensive Review of Generative AI in Finance (FinTech, 2024)"

mcp = MCPServer(
    "genai-finance-paper",
    instructions=f"Answers questions about one 19-page paper: {PAPER}. "
    "Cite page numbers, and say so if the passages don't contain the answer.",
)


class Passage(BaseModel):
    page: int | None
    text: str


class Answer(BaseModel):
    answer: str
    pages: list[int]


Question = Annotated[str, Field(min_length=1, max_length=1000)]


def load_rag():
    """Import rag_chain on first use, because loading the embedding model is slow."""
    missing = [k for k in ("PINECONE_API_KEY", "GROQ_API_KEY") if not os.getenv(k)]
    if missing:
        raise ToolError(f"Missing {', '.join(missing)}. Add it to the project's .env file.")
    try:
        import rag_chain
    except Exception as e:
        raise ToolError(f"Could not load the RAG pipeline ({type(e).__name__}).") from e
    return rag_chain


def retrieve(rag, query, k):
    if not query.strip():
        raise ToolError("The question is empty.")
    try:
        return rag.vectorstore.similarity_search(query, k=k)
    except Exception as e:
        raise ToolError(f"Pinecone search failed ({type(e).__name__}). Try again.") from e


def page_of(doc):
    # PyPDFLoader counts pages from 0; PDF viewers count from 1
    page = doc.metadata.get("page")
    return int(page) + 1 if page is not None else None


@mcp.tool()
def search_paper(
    query: Question,
    k: Annotated[int, Field(ge=1, le=15, description="How many passages to return")] = 6,
) -> list[Passage]:
    """Search a research paper on generative AI in finance (LLMs, synthetic data,
    benchmarks such as FinanceBench). Returns the closest passages with PDF page numbers.
    Use this to gather evidence and write your own answer."""
    docs = retrieve(load_rag(), query, k)
    return [Passage(page=page_of(d), text=d.page_content) for d in docs]


@mcp.tool()
def ask_paper(question: Question) -> Answer:
    """Ask the paper's own RAG chatbot a question. Returns its finished answer and the
    pages it read, or "I don't know" if the paper doesn't cover it. Use this when the user
    wants the chatbot's answer; otherwise prefer search_paper."""
    rag = load_rag()
    docs = retrieve(rag, question, k=6)
    text = rag.llm.invoke(rag.prompt.format(context=rag.format_docs(docs), question=question))
    if text.startswith("API Error"):  # rag_chain returns errors as text
        raise ToolError("The Groq model call failed. Check GROQ_API_KEY or try again shortly.")
    refused = "i don't know" in text.lower().replace("\u2019", "'")
    pages = [] if refused else sorted({p for p in map(page_of, docs) if p is not None})
    return Answer(answer=text.strip(), pages=pages)

@mcp.tool()
def get_page(page_number: int) -> str:
    """Get text from a specific PDF page. Use when the user asks about a page by number 
    or when search_paper returns a passage that's cut off mid-sentence"""
    pdf_path = Path(__file__).parent/"data/document.pdf"
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    if page_number < 1 or page_number > len(documents):
        raise ToolError("Invalid page number. Must be 1-"+str(len(documents)))
    return documents[page_number-1].page_content

if __name__ == "__main__":
    mcp.run()
