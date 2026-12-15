# AI/ML Portfolio Projects — Deepthi K

Personal portfolio projects (December 2026) demonstrating production-style AI engineering across retrieval, agents, fine-tuning, streaming ML, and platform tooling.

Portfolio: https://deepthi-k-portfolio.vercel.app/

| Project | What it does | Key skills |
|---|---|---|
| [rag-doc-qa](rag-doc-qa/) | Retrieval-augmented generation service: document ingestion, chunking, embeddings, FAISS vector search, cited LLM answers via FastAPI, plus an offline evaluation script | RAG, LangChain, FAISS, FastAPI, LLM evaluation |
| [langgraph-agent](langgraph-agent/) | Multi-step tool-calling agent as a LangGraph state graph (planner, executor, human-in-the-loop approval) with calculator, search, and read-only SQL tools | LangGraph, AI agents, tool calling, human-in-the-loop |
| [llm-finetuning-eval](llm-finetuning-eval/) | LoRA/PEFT fine-tuning of a small open model with a base-vs-tuned evaluation harness (RAGAS-style metrics) and Weights & Biases tracking | LLM fine-tuning (LoRA/PEFT), LLM evaluation, Weights & Biases, Hugging Face |
| [kafka-streaming-ml](kafka-streaming-ml/) | Real-time ML inference over a Kafka event stream with rolling model monitoring and PSI drift detection | Apache Kafka, streaming inference, model monitoring, drift detection |
| [mcp-k8s-platform](mcp-k8s-platform/) | Model Context Protocol server with document-search, calculator, and database tools; FastAPI service with a Streamlit UI; Kubernetes manifests and GitHub Actions CI | MCP, Kubernetes, GitHub Actions, Streamlit, Docker |

Each project folder has its own README with architecture, setup, and run instructions.
