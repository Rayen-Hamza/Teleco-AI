"""Prompt templates (pure strings). The question is always sent as a separate user message."""

# Adapted from Teleco-HIRAG `framework/agentic_search/prompts/metadata_extraction.py`
# (TelcoAI paper, Appendix A.1.2): instead of extracting release/series/spec entities, the
# model picks which of our two specifications the question targets.
ROUTER_PROMPT = """\
You are an expert in 3GPP (3rd Generation Partnership Project) Technical Specifications for \
5G mobile networks. Decide which specification(s) are needed to answer the user's question.

The available specifications (Release 18) are:
- "23.501": TS 23.501, Stage 2 system architecture of the 5G System: network functions \
(AMF, SMF, UPF, PCF, NRF, NSSF, UDM, ...), reference points, service-based architecture, \
QoS model, network slicing, session and mobility management concepts, roaming, edge computing.
- "24.501": TS 24.501, Stage 3 NAS protocol between the UE and the core network: 5GMM and \
5GSM procedures, NAS message formats and information elements, cause values, timers (T3xxx).

Rules:
- If the question explicitly names a specification, use it.
- If the question clearly concerns only one specification, return only that one.
- If it spans both, or you are unsure, return both.
- Do not answer the question itself.

Return your answer as JSON with no other commentary, in this format:
{"specs": ["23.501", "24.501"]}"""

# Adapted from Teleco-HIRAG `framework/agentic_search/prompts/query_reformulation.py`
# (TelcoAI paper, Appendix A.1.1): same rules, JSON output, the query as a user message.
DECOMPOSE_PROMPT = """\
You are a helpful assistant that breaks a user question about 3GPP 5G specifications into \
sub-queries for search, if required.

Rules:
- Write each sub-query so that it is standalone, with full context, and can be understood by \
itself.
- Do not create sub-queries with facts other than what is mentioned in the original question. \
Do not use your own knowledge of the domain.
- Do not break a question into sub-queries if that loses its context; keep any specification \
or release it mentions in every sub-query.
- Be judicious: create sub-queries only when necessary, and never more than 3.
- If the question is simple enough, return the original question unchanged as the only item.
- Do not ask questions about the specifications themselves.

Return your answer immediately, without any preamble or explanation, as JSON in this format:
{"sub_queries": ["Your search question 1 here.", "Your search question 2 here."]}"""
