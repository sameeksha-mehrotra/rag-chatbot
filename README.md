# RAG Document Chatbot for Generative AI in Finance

A deployed retrieval-augmented generation (RAG) chatbot that answers questions about the research paper *A Comprehensive Review of Generative AI in Finance* (FinTech, 2024). Answers cite the PDF pages they came from. A 30-question eval set measures how well it works.

**🔗 Live demo:** [sameekshas-rag-chatbot.streamlit.app](https://sameekshas-rag-chatbot.streamlit.app)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logo=langchain&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-000000?style=flat)
![Groq](https://img.shields.io/badge/Groq-F55036?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

---

## 🎯 Highlights

- **End-to-end RAG pipeline:** PDF ingestion and chunking, sentence-transformer embeddings, a Pinecone vector index, and LLM answer generation through Groq
- **Grounded answers with citations:** the app shows the page numbers and source passages behind every answer, and says "I don't know" when the paper doesn't cover the question
- **Measured with an eval set:** answer accuracy improved from **18/30 to 22/30** after tuning retrieval and the prompt. The retriever finds a correct page for **25 of 27** answerable questions, and the bot correctly refuses **3 of 3** questions the paper can't answer.
- **Deployed:** live on Streamlit Community Cloud, with API keys stored in Streamlit Secrets and retry handling for rate limits and dropped connections
- **Usable from Claude:** an MCP server exposes the paper as tools, so Claude Desktop can search it and cite pages

---

## 🏗️ How It Works

```mermaid
flowchart LR
    A[PDF paper] -->|PyPDFLoader| B[Pages]
    B -->|500-char chunks, 50 overlap| C[Chunks]
    C -->|all-MiniLM-L6-v2| D[(Pinecone index)]
    Q[User question] -->|embed| D
    D -->|top 6 chunks| P[Grounded prompt]
    Q --> P
    P -->|gpt-oss-20b via Groq| R[Answer + page citations]
```

| Step | Choice | Why |
|---|---|---|
| Chunking | `RecursiveCharacterTextSplitter`, 500 characters, 50 overlap | Small chunks keep each retrieved passage focused on one idea |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) | Fast, free, and strong for semantic search |
| Vector store | Pinecone serverless index, cosine similarity | Managed and persistent, so the deployed app doesn't re-embed on every load |
| Retrieval | Similarity search, **k = 6** | Raising k from 3 to 6 improved right-page retrieval from 22/27 to 25/27 |
| LLM | `openai/gpt-oss-20b` on Groq, temperature 0.3 | Low latency and low temperature for factual answers |
| Prompt | Answer **only** from the context, or reply "I don't know" | Keeps the model from making things up |

---

## 🔌 Use It from Claude (MCP Server)

`mcp_server.py` exposes this project through the [Model Context Protocol](https://modelcontextprotocol.io), so an AI app like Claude Desktop can use the paper as a data source.

![Claude Desktop calling search_paper and citing page 10](docs/mcp-demo.png)

| Tool | Returns | Who writes the answer |
|---|---|---|
| `search_paper(query, k=6)` | Matching passages with page numbers | The AI app calling it |
| `ask_paper(question)` | A finished answer and the pages it read, or "I don't know" | This project's own prompt and LLM |
| `get_page(page_number)` | The full text of one PDF page | The AI app calling it |

**Set it up** (after steps 1–3 of Setup and Installation below):
```bash
pip install -r requirements-mcp.txt
```
Add this to your Claude Desktop config (**Settings → Developer → Edit Config**), using the full paths on your machine, then restart the app:
```json
{
  "mcpServers": {
    "genai-finance-paper": {
      "command": "/full/path/to/rag-chatbot/venv/bin/python",
      "args": ["/full/path/to/rag-chatbot/mcp_server.py"]
    }
  }
}
```

> **Limitation:** the server controls what its tools return, not what the AI app says next. In testing, `ask_paper` correctly answered "I don't know" to an out-of-scope question, and Claude then added a figure from its own knowledge, labeled as unverified.

---

## 📊 Evaluation

`eval.py` runs 30 questions through the same retrieval settings, prompt, and LLM as the app. For each question it records the answer, the pages retrieved, whether an expected page was among them, and how long the answer took. The graded results, with expected answers, scores, and notes, are in [`eval_results.csv`](eval_results.csv).

**Grading:** *Correct* has the key facts and adds nothing the paper doesn't say. *Partial* misses part of the expected answer or adds an unsupported detail. *Wrong* is a wrong answer, or "I don't know" when the paper has the answer.

| Question type | Count | What it tests | At least one right page retrieved |
|---|---|---|---|
| Lookup | 15 | A single fact from one section | 13 / 15 |
| Cross-section | 8 | Combining information from 2+ pages | 8 / 8 |
| Number / table | 4 | Exact figures, cluster counts | 4 / 4 |
| Unanswerable | 3 | Correctly saying "I don't know" | 3 / 3 refused ✅ |

**Answer accuracy:** 18/30 → **22/30** after two changes:
1. Raised retrieval `k` from 3 to 6, so the model sees more of the relevant passages (18 → 20)
2. Wrote a stricter grounding prompt that tells the model to read every passage for specific numbers and names, and not to add outside facts (20 → 22)

**Latency:** median answer time is about 0.7 seconds. Some answers take around 10 seconds when the Groq free tier rate-limits a request and the retry logic waits.

### Claude vs. the chatbot

I ran the same 30 questions through Claude Desktop, using only the `search_paper` tool, and graded the answers with the same rubric. All answers and grades are in [`eval_results_mcp.csv`](eval_results_mcp.csv).

| | Correct | Partial | Wrong |
|---|---|---|---|
| This chatbot (gpt-oss-20b) | 22 | 3 | 5 |
| Claude + `search_paper` | **26** | 3 | 1 |

- Claude correctly answered 4 of the 5 questions the chatbot got wrong, and refused all 3 unanswerable ones.
- It scored lower than the chatbot on 2 cross-section questions (22 and 23), where its answers left out a key point.
- Its one wrong answer was a search miss: asking directly for the number of outlier papers doesn't return the table that has it, even at `k=15`. A broader question about all the clusters did find it.
- **Caveats:** this is a single run, with questions asked in batches of 10. It compares two full setups, so part of the gain likely comes from Claude being a stronger model that can search more than once.

---

## 👩🏽‍💻 Setup and Installation

**1. Clone the repo and install dependencies**
```bash
git clone https://github.com/sameeksha-mehrotra/rag-chatbot.git
cd rag-chatbot
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Add your API keys.** Create a `.env` file in the project root:
```
PINECONE_API_KEY=your_pinecone_key
GROQ_API_KEY=your_groq_key
```
Both have free tiers: [Pinecone](https://www.pinecone.io/) and [Groq](https://console.groq.com/).

**3. Index the document.** Put your PDF at `data/document.pdf`, then run:
```bash
python ingest.py
```
This chunks the PDF, embeds the chunks, and creates and fills a Pinecone index named `rag-chatbot`. Any vectors already in that index are cleared first.

**4. Run the app**
```bash
streamlit run app.py
```

**5. (Optional) Re-run the evaluation**
```bash
python eval.py
```
Results are written to `eval_run.csv`, so the graded files aren't overwritten.

> **Using your own document:** replace `data/document.pdf`, re-run `ingest.py`, update the questions in `eval.py`, and change the paper's title and descriptions in `app.py` and `mcp_server.py`.

---

## 📁 Project Structure

```
├── app.py              # Streamlit chat UI with page citations
├── ingest.py           # PDF → chunks → embeddings → Pinecone
├── rag_chain.py        # Retriever + LLM + prompt chain (used by eval.py and mcp_server.py)
├── eval.py             # 30-question evaluation script
├── eval_results.csv    # Chatbot answers and grades
├── eval_results_mcp.csv # Claude + search_paper answers and grades
├── mcp_server.py       # MCP server: search_paper, ask_paper and get_page tools
├── requirements-mcp.txt # Extra dependency for the MCP server
├── docs/               # README images
├── data/               # Source PDF
└── requirements.txt
```

---

## 🚀 Next Steps

- **Score answer correctness automatically** with an LLM grader or exact-match checks, so every eval run measures accuracy and not just retrieval
- **Fix the 2 retrieval misses** on lookup questions about page 1 (title page facts). Try hybrid search (BM25 plus embeddings) or a reranker.
- **Experiment with chunking:** compare chunk sizes and semantic chunking against the current 500-character split
- **Add monitoring** for latency, refusal rate, and token usage in the live app
- **Support multiple documents**, with per-document filtering in Pinecone metadata

---

## 🙋🏽‍♀️ Author

**Sameeksha Mehrotra** · CS @ UT Austin
[LinkedIn](https://www.linkedin.com/in/sameeksha-mehrotra) · [GitHub](https://github.com/sameeksha-mehrotra)
