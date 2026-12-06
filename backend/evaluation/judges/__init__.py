"""LLM-judge evaluation (T14): RAGAS behind one `Judge` protocol, with several judge LLMs.

The judge modules import only pydantic, python-dotenv, httpx and each other (plus their framework),
never `spec_rag`: they read the T13 answer records and never call the pipeline.
"""
