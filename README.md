# AI Research Assistant

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logoColor=white&logo=python)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logoColor=white&logo=langchain)](https://python.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=flat&logoColor=white&logo=langgraph)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=flat&logoColor=white)](https://qdrant.tech/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat&logoColor=black&logo=huggingface)](https://huggingface.co/sentence-transformers)
[![Ollama](https://img.shields.io/badge/Ollama-333333?style=flat&logoColor=white&logo=ollama)](https://ollama.com/)
[![Mistral](https://img.shields.io/badge/Mistral-FA520F?style=flat&logoColor=white)](https://ollama.com/library/mistral)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logoColor=white&logo=streamlit)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logoColor=white&logo=opencv)](https://opencv.org/)
[![PyMuPDF](https://img.shields.io/badge/PyMuPDF-E3405B?style=flat&logoColor=white)](https://pymupdf.readthedocs.io/)

An end-to-end Retrieval-Augmented Generation (RAG) system for academic literature review. It ingests AI/ML papers from arXiv, answers researcher questions strictly from retrieved context, extracts scope/limitations and dataset names from a paper, and auto-generates a narrated slide-video summary — all with open-source LLMs and no closed APIs.

## Features

- **Hybrid semantic search** over an arXiv paper collection (dense + sparse vectors)
- **Context-grounded Q&A** — answers are restricted to retrieved paper content
- **Information extraction** — pulls future-research gaps from stated limitations, and literal dataset names used in a paper
- **Video generation** — turns a paper's summary into a narrated, slide-style MP4
- **Streamlit frontends** for chat/search and for video generation

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[arXiv papers<br/>ArxivLoader] --> B[Semantic chunking<br/>SemanticChunker]
        B --> C[(Qdrant Vector DB<br/>dense + sparse / HYBRID)]
    end

    subgraph "Retrieval & QA"
        D[User question] --> E[Query optimisation prompt]
        E --> F[Hybrid top-k search]
        C --> F
        F --> G[Mistral via Ollama]
        G --> H[Answer]
    end

    subgraph "Information Extraction"
        F --> I[Scope extractor<br/>limitations to research gaps]
        F --> J[Dataset extractor<br/>dataset names]
    end

    subgraph "Video Generation"
        H --> K[Rewrite to conversational script]
        K --> L[gTTS narration]
        K --> M[PyMuPDF/OpenCV<br/>PDF pages to frames]
        L --> N[MoviePy: stitch audio + frames]
        M --> N
        N --> O[Narrated MP4]
    end
```

## Tech Stack

- **Orchestration:** Python, LangChain, LangGraph
- **Embeddings:** HuggingFace (`BAAI/bge-base-en-v1.5`), BM25 (sparse)
- **Vector store:** Qdrant (hybrid retrieval, `RetrievalMode.HYBRID`)
- **LLM:** Ollama (Mistral, swappable for e.g. `deepseek-r1`)
- **PDF → video:** PyMuPDF, OpenCV, MoviePy, gTTS
- **Frontend:** Streamlit

## Project Structure

```
notebooks/
  data_ingestion.ipynb      # fetch + chunk + index arXiv papers into Qdrant
  paper_retrieval.ipynb     # hybrid search + question answering
  scope_extraction.ipynb    # limitations -> future research gaps
  dataset_extraction.ipynb  # extracts dataset names used in a paper
  video_generation.ipynb    # paper summary -> narrated MP4
prompts/                    # prompt templates for QA, scope, and dataset extraction
frontend/
  frontend.py               # Streamlit chat/search UI
  video_frontend.py         # Streamlit video-generation UI
requirements.txt
report.pdf                  # project writeup
```

## Installation

```bash
git clone https://github.com/AlizaSaadi/AI-Research-Assistant.git
cd AI-Research-Assistant
pip install -r requirements.txt
```

### Configuration

Credentials and connection settings live in a local `configs.py` (not committed) — create one from this template:

```python
QDRANT_API_KEY = "your-qdrant-api-key"
QDRANT_URL = "https://your-qdrant-instance"
OLLAMA_URL = ""
```

Qdrant can be self-hosted via Docker or used via Qdrant Cloud. Ollama must be running locally (or reachable at `OLLAMA_URL`) with the target model pulled, e.g. `ollama pull mistral`.

## Usage

1. Run `notebooks/data_ingestion.ipynb` to index a slice of arXiv papers into Qdrant (lower `top_k_results` for a quick test run).
2. Run the Streamlit chat UI to ask questions and extract scope/dataset info from indexed papers:
   ```bash
   streamlit run frontend/frontend.py
   ```
3. Run the video-generation UI to turn a paper's summary into a narrated MP4:
   ```bash
   streamlit run frontend/video_frontend.py
   ```

## Deployment Notes

- Runs on CPU; use a GPU or a stronger CPU for lower latency.
- Swap the Ollama model to trade accuracy for speed.
- To scale: run ingestion as a Spark/Flink job, shard Qdrant, and front the pipelines with FastAPI.

## Collaborators

- [Aliza Saadi](https://github.com/AlizaSaadi)
- [Mehrunisa Nasir](https://github.com/mehru4321)
