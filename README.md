# Auto Skill Agent

Searches for recent remote jobs open to candidates in India, retrieves public company information, and drafts outreach messages. Results are written to `output/emails.json`; the program does not send email automatically.

## Requirements

- Python 3.10 or newer
- A Serper API key for web search

OpenAI is optional. When `OPENAI_API_KEY` is configured, the app uses OpenAI embeddings for passage ranking and GPT-4o-mini to draft messages. Without it, retrieval uses lexical ranking and messages use a local template.

## Setup

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install requests beautifulsoup4 python-dotenv
```

For OpenAI-generated embeddings and messages, also install:

```bash
python -m pip install openai
```

Create a `.env` file in this directory:

```dotenv
SERP_API_KEY=your_serper_api_key
# Optional:
OPENAI_API_KEY=your_openai_api_key
```

Keep `.env` private; do not commit API keys.

## Configure skills and run

Add one skill per line in `skills.txt`, then run:

```bash
python auto_skill_agent.py
```

The search keeps direct listings from the approved job boards, requires remote/India evidence, and excludes postings older than 21 days or without a verifiable date. Salary is not used as a filter. The result file is regenerated on each run.

## Output

Review `output/emails.json` before using any drafted message. Check the listing and the source context; edit placeholders and details to match your experience. Email sending is disabled by default.
