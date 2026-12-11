"""Replace the chatbot's Pinecone vectors (and MongoDB chunk records) with the latest resume.

Usage:
    python scripts/reload_chatbot_vectors.py

Reads ADMIN_USERNAME / ADMIN_PASSWORD from environment or prompts interactively.
Deletes all existing chatbot vectors, then uploads the resume text so the
chatbot answers from the latest details.
"""

import getpass
import os

from update_from_resume import BASE_URL, request_json

RESUME_TEXTS = [
    (
        "VEERABABU PILLI is a Generative AI and Python Developer based in Hyderabad, India. "
        "Contact: pveerababu199966@gmail.com, +91 9666947399, linkedin.com/in/veerababu-pilli-44b3991b0, "
        "github.com/veerababu74. Professional summary: 4.5+ years of professional experience in software "
        "engineering, backend development, and AI-powered application development. Experienced in building LLM "
        "applications, Retrieval-Augmented Generation (RAG) pipelines, multi-agent workflows, and scalable REST APIs "
        "using Python, FastAPI, LangChain, and LangGraph. Hands-on experience with Azure OpenAI, Azure AI Foundry, "
        "Azure AI Search, Google Vertex AI, and Model Context Protocol (MCP). Skilled in hybrid retrieval, agent "
        "orchestration, prompt engineering, structured outputs, API security, and Generative AI evaluation."
    ),
    (
        "PROFESSIONAL EXPERIENCE - Senior Software Engineer at PwC India, Hyderabad, India (09/2026 - Present). "
        "Designed and prototyped Generative AI and Agentic AI workflows using Python, LangChain, and LangGraph, "
        "focusing on modular architecture, scalability, and maintainability. Developed proof-of-concept multi-agent "
        "workflows with agent orchestration, dynamic routing, tool calling, shared state management, and "
        "human-in-the-loop mechanisms. Designed RAG-based solutions with document processing, embeddings, hybrid "
        "retrieval, contextual grounding, and structured response generation. Integrated LLM-powered workflows with "
        "FastAPI REST APIs and external tools using Model Context Protocol (MCP). Developed evaluation approaches for "
        "Generative AI applications covering response accuracy, groundedness, hallucination detection, retrieval "
        "quality, and agent task completion. Designed reliability and security mechanisms for agentic workflows, "
        "including exception handling, retry strategies, checkpointing, prompt injection mitigation, and tool "
        "authorization. Explored AI workflow observability through execution tracing, token usage, latency "
        "monitoring, and agent performance evaluation."
    ),
    (
        "PROFESSIONAL EXPERIENCE - Python & GenAI Developer at Tata Consultancy Services, Hyderabad, India "
        "(05/2022 - 09/2026). Converted business requirements into Python modules with clear separation between data "
        "processing, AI/ML logic, and API layers, and enforced data integrity using Pydantic schemas. Designed and built "
        "REST APIs using FastAPI that connect business logic to GenAI and ML models. Ensured API security and reliability "
        "with request validation, error handling, authentication, and middleware. Integrated APIs with MySQL and MongoDB "
        "for structured and unstructured AI data. Provisioned and managed Azure AI Foundry environments, deploying Azure "
        "OpenAI and other LLMs with version control, quota optimization, and secure endpoints. Built end-to-end Azure AI "
        "solutions using Azure OpenAI, Azure AI Search, Azure Vision, Azure Storage, Azure App Service, and Azure Key "
        "Vault. Architected production-grade RAG pipelines using Azure AI Search (hybrid BM25 + vector search) and "
        "LangChain, improving domain-specific query accuracy. Orchestrated agentic AI workflows with LangGraph, enabling "
        "autonomous decision-making across multi-step, multi-tool pipelines. Used Google Vertex AI Studio to integrate "
        "Gemini, Imagen, and Veo models into Python workflows. Applied prompt engineering techniques (chain-of-thought, "
        "few-shot, structured outputs) for recipe generation, caption automation, and content personalization. Deployed "
        "FastMCP-based MCP servers on Azure App Service so LLMs can call external tools and business APIs in a "
        "standardised way. Implemented ML solutions end-to-end, from data collection and labelling to training, "
        "evaluation, and deployment as API-accessible services, including Logistic Regression, Random Forest, and "
        "XGBoost multi-class classifiers built with Scikit-learn."
    ),
    (
        "SKILLS: Programming Languages: Python. Generative AI: LLMs (GPT, Gemini, Claude, Llama), RAG, Prompt "
        "Engineering, Agentic AI, MCP. Agentic AI and LLM Systems: LLM Agents, Multi-Agent Systems, Tool Calling, "
        "Function Calling, Agent Orchestration with LangGraph, MCP (Model Context Protocol) Servers. Frameworks and "
        "Libraries: FastAPI, Flask, LangChain, LangGraph, Azure Agent Framework, NumPy, Pandas, Scikit-learn, FastMCP. "
        "Backend and APIs: FastAPI, Flask, REST APIs, Pydantic. Background Processing and Caching: Celery, Redis, "
        "asynchronous task processing, task queues. Machine Learning: Linear Regression, Logistic Regression, Decision "
        "Trees, Random Forest, XGBoost. Cloud Platforms: Microsoft Azure (Azure OpenAI, AI Foundry, AI Search, Vision, "
        "App Services, Storage) and Google Cloud (Google Gemini Enterprise Agent Platform). Databases: MySQL, MongoDB, "
        "Vector Databases (FAISS, ChromaDB, Azure AI Search). DevOps and Tools: Azure DevOps, Azure Repos, Git, GitHub, "
        "VS Code, GitHub Copilot, Cursor."
    ),
    (
        "EDUCATION: Bachelor of Technology in Electronics and Communication Engineering (B.Tech ECE), VSM College of "
        "Engineering, Ramachandrapuram. CERTIFICATIONS: Microsoft Certified: Azure Fundamentals (AZ-900) and Microsoft "
        "Certified: Azure AI Fundamentals (AI-900)."
    ),
]


def main():
    username = os.getenv("ADMIN_USERNAME") or input("Portfolio admin username: ").strip()
    password = os.getenv("ADMIN_PASSWORD") or getpass.getpass("Portfolio admin password: ")

    auth = request_json("POST", "/api/auth/login", {"username": username, "password": password})
    token = auth["access_token"]
    print("Authenticated against", BASE_URL)

    request_json("DELETE", "/api/chatbot/vectors", token=token)
    print("Cleared old chatbot vectors")

    payload = {
        "texts": RESUME_TEXTS,
        "metadata": [{"source": "resume-2026", "section": f"part-{i + 1}"} for i in range(len(RESUME_TEXTS))],
        "chunk_size": 500,
        "chunk_overlap": 50,
    }
    result = request_json("POST", "/api/chatbot/upload-vectors", payload, token)
    print(result.get("message", result))
    print("Done! The chatbot now answers from the latest resume.")


if __name__ == "__main__":
    main()
