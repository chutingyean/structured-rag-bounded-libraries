"""Local provider settings for the language-model steps (answer writer, claim guard, judges).

Retrieval and every number in the main results use no language model, so these can stay blank.
Fill them in, or set the matching environment variables, only to rerun the answer-level study.
"""

PROVIDER = "openai-compatible"
MODEL = "gpt-4.1-mini"
BASE_URL = "https://api.openai.com/v1"
API_KEY = ""  # or set OPENAI_API_KEY

GEMINI_API_KEY = ""  # or set GEMINI_API_KEY
GEMINI_MODEL = "gemini-3.1-flash-lite"

PAGEINDEX_API_KEY = ""
PAGEINDEX_BASE_URL = "https://api.pageindex.ai"
