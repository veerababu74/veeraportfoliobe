"""Sync Veera's latest resume (PwC India + TCS, 4.5+ yrs) to veeraportfoliobe.

Usage:
    python scripts/update_from_resume.py

Reads ADMIN_USERNAME / ADMIN_PASSWORD from environment or prompts interactively,
authenticates against https://veeraportfoliobe.vercel.app/api/auth/login, and
updates profile, about, experience, and skills. Because both veeraportfoliofe
and veeragenai_projects_fe read from veeraportfoliobe, all frontends update
immediately.
"""

import getpass
import json
import os
import urllib.error
import urllib.request

BASE_URL = os.getenv("PORTFOLIO_API_URL", "https://veeraportfoliobe.vercel.app").rstrip("/")
TCS_EXPERIENCE_ID = "69a2edcccbe040fc70ef6eeb"


def request_json(method: str, path: str, payload=None, token: str | None = None):
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} -> {err.code}: {body}") from err


def main():
    username = os.getenv("ADMIN_USERNAME") or input("Portfolio admin username: ").strip()
    password = os.getenv("ADMIN_PASSWORD") or getpass.getpass("Portfolio admin password: ")

    auth = request_json("POST", "/api/auth/login", {"username": username, "password": password})
    token = auth["access_token"]
    print("Authenticated against", BASE_URL)

    # 1. Update Profile (preserve existing URLs/images)
    current_profile = request_json("GET", "/api/profile/") or {}
    updated_profile = {
        **current_profile,
        "full_name": "VEERABABU PILLI",
        "tagline": "Senior Software Engineer at PwC India | Python & GenAI Developer | LangChain, LangGraph & RAG Expert",
        "bio": (
            "Generative AI and Python Developer with 4.5+ years of experience in software engineering, "
            "backend development, and AI-powered applications. Specialized in LLM applications, RAG pipelines, "
            "multi-agent workflows, MCP servers, and scalable FastAPI services across Azure AI and Google Vertex AI."
        ),
        "email": "pveerababu199966@gmail.com",
        "phone": "+91 9666947399",
        "location": "Hyderabad, India",
        "github_url": "https://github.com/veerababu74",
        "linkedin_url": "https://www.linkedin.com/in/veerababu-pilli-44b3991b0/",
    }
    updated_profile.pop("updated_at", None)
    request_json("PUT", "/api/profile/", updated_profile, token)
    print("Updated /api/profile/")

    # 2. Update About
    current_about = request_json("GET", "/api/profile/about") or {}
    updated_about = {
        **current_about,
        "title": "About Me",
        "description": (
            "Generative AI and Python Developer with 4.5+ years of professional experience in software engineering, "
            "backend development, and AI-powered application development across PwC India and Tata Consultancy Services. "
            "Experienced in building LLM applications, Retrieval-Augmented Generation (RAG) pipelines, multi-agent "
            "workflows, and scalable REST APIs using Python, FastAPI, LangChain, and LangGraph. Hands-on experience "
            "with Azure OpenAI, Azure AI Foundry, Azure AI Search, Google Vertex AI, and Model Context Protocol (MCP). "
            "Skilled in hybrid retrieval, agent orchestration, prompt engineering, structured outputs, API security, "
            "and Generative AI evaluation & observability."
        ),
        "highlights": [
            "Senior Software Engineer at PwC India designing Generative AI & Agentic AI workflows",
            "4.5+ years of experience across PwC India and Tata Consultancy Services",
            "Multi-agent orchestration with LangGraph, dynamic routing, tool calling & human-in-the-loop",
            "Production RAG & hybrid retrieval (BM25 + vector search) with Azure AI Search & LangChain",
            "FastAPI & FastMCP servers exposing standardized tools and enterprise APIs to LLMs",
            "GenAI evaluation, hallucination detection, prompt injection mitigation & observability",
            "Azure AI (OpenAI, AI Foundry, AI Search, Vision, Key Vault) & Google Vertex AI (Gemini, Imagen, Veo)",
            "Microsoft Certified: Azure Fundamentals (AZ-900) and Azure AI Fundamentals (AI-900)",
        ],
    }
    updated_about.pop("updated_at", None)
    request_json("PUT", "/api/profile/about", updated_about, token)
    print("Updated /api/profile/about")

    # 3. Update Experience (add PwC India if not present, update TCS end date)
    existing_exp = request_json("GET", "/api/content/experience") or []
    pwc_exists = any("pwc" in (e.get("company") or "").lower() for e in existing_exp)

    pwc_payload = {
        "company": "PwC India",
        "role": "Senior Software Engineer",
        "description": (
            "Designed and prototyped Generative AI and Agentic AI workflows using Python, LangChain, and LangGraph, "
            "focusing on modular architecture, scalability, and maintainability. Developed proof-of-concept multi-agent "
            "workflows incorporating agent orchestration, dynamic routing, tool calling, shared state management, and "
            "human-in-the-loop mechanisms. Designed RAG-based solutions with document processing, embeddings, hybrid "
            "retrieval, contextual grounding, and structured response generation. Integrated LLM-powered workflows with "
            "FastAPI REST APIs and external tools using Model Context Protocol (MCP). Developed GenAI evaluation "
            "approaches for response accuracy, groundedness, hallucination detection, retrieval quality, and agent task "
            "completion. Designed reliability and security mechanisms including exception handling, retry strategies, "
            "checkpointing, prompt injection mitigation, tool authorization, and execution tracing / observability."
        ),
        "start_date": "Sep 2026",
        "end_date": "Present",
        "is_current": True,
        "technologies": [
            "Python", "LangChain", "LangGraph", "FastAPI", "RAG", "Multi-Agent Systems",
            "MCP", "Azure OpenAI", "GenAI Evaluation", "Observability",
        ],
        "company_logo_url": "",
        "order": 0,
    }
    if not pwc_exists:
        request_json("POST", "/api/content/experience", pwc_payload, token)
        print("Added PwC India experience")
    else:
        print("PwC India experience already exists; skipping insert")

    tcs_payload = {
        "company": "Tata Consultancy Services",
        "role": "Python & GenAI Developer",
        "description": (
            "Converted business requirements into modular Python backend services with Pydantic validation and scalable "
            "FastAPI REST APIs integrated with MySQL and MongoDB. Provisioned and managed Azure AI Foundry environments, "
            "deploying Azure OpenAI and other LLMs with version control, quota optimization, and Azure Key Vault secrets. "
            "Architected production-grade RAG pipelines using Azure AI Search (hybrid BM25 + vector search) and LangChain. "
            "Orchestrated multi-step agentic workflows using LangGraph and deployed FastMCP servers on Azure App Service. "
            "Integrated Google Vertex AI Studio (Gemini, Imagen, Veo) for text, image, and video generation, and built "
            "end-to-end Scikit-learn multi-class classification models (Logistic Regression, Random Forest, XGBoost)."
        ),
        "start_date": "May 2022",
        "end_date": "Sep 2026",
        "is_current": False,
        "technologies": [
            "Python", "FastAPI", "Flask", "Pydantic", "MySQL", "MongoDB",
            "Azure OpenAI", "Azure AI Foundry", "Azure AI Search", "Azure Vision",
            "Azure Key Vault", "LangChain", "LangGraph", "FastMCP",
            "Google Vertex AI", "Gemini", "Imagen", "Veo", "Scikit-learn", "XGBoost",
        ],
        "company_logo_url": "",
        "order": 1,
    }
    if any(e.get("id") == TCS_EXPERIENCE_ID for e in existing_exp):
        request_json("PUT", f"/api/content/experience/{TCS_EXPERIENCE_ID}", tcs_payload, token)
        print("Updated TCS experience (May 2022 - Sep 2026)")

    # 4. Add new skills from latest resume (skipping duplicates)
    existing_skills = request_json("GET", "/api/content/skills") or []
    existing_names = {(s.get("name") or "").strip().lower() for s in existing_skills}
    next_order = len(existing_skills)

    new_skills = [
        ("Claude (Anthropic)", "Generative AI", 85),
        ("Llama", "Generative AI", 82),
        ("Agentic AI", "Generative AI", 90),
        ("MCP", "Generative AI", 88),
        ("REST APIs", "Backend & APIs", 92),
        ("Pydantic", "Backend & APIs", 90),
        ("Celery", "Background Processing & Caching", 82),
        ("Redis", "Background Processing & Caching", 82),
        ("Asynchronous Task Processing", "Background Processing & Caching", 84),
        ("Task Queues", "Background Processing & Caching", 82),
        ("Azure Storage", "Cloud Platforms", 85),
        ("Google Gemini Enterprise Agent Platform", "Cloud Platforms", 84),
        ("Azure Repos", "Tools & DevOps", 85),
        ("GitHub", "Tools & DevOps", 90),
        ("VS Code", "Tools & DevOps", 92),
        ("GitHub Copilot", "Tools & DevOps", 88),
        ("Cursor", "Tools & DevOps", 90),
    ]
    added = 0
    for name, category, proficiency in new_skills:
        if name.lower() in existing_names:
            continue
        request_json(
            "POST",
            "/api/content/skills",
            {"name": name, "category": category, "icon_url": "", "proficiency": proficiency, "order": next_order},
            token,
        )
        next_order += 1
        added += 1
    print(f"Added {added} new skills")
    print("Done! Both veeraportfoliofe and veeragenai_projects_fe (/about) now reflect your updated resume.")


if __name__ == "__main__":
    main()
