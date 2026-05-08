Here is a polished `README.md` for your GitHub repo—ready to copy into your root folder.

```markdown
# Support Triage Agent

A **terminal-based AI agent** that triages support tickets across three ecosystems—**HackerRank**, **Claude**, and **Visa**—using only a provided local support corpus.

Built for the [HackerRank Orchestrate](https://github.com/interviewstreet/hackerrank-orchestrate-may26) hackathon (May 2026).

---

## What It Does

For each row in a CSV of support tickets, the agent:

- Retrieves the most relevant help articles from a local corpus (773 Markdown files)
- Classifies the ticket into a product area and request type
- Decides whether to **reply** directly or **escalate** to a human
- Generates a grounded, non‑hallucinated response

All output is written to a new CSV with five prediction columns.

---

## Quick Setup

Detailed instructions are in the [`code/README.md`](code/README.md). The short version:

```bash
cd code
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Set your Groq API key in a `.env` file:
```
GROQ_API_KEY=gsk_...
```

Run the agent:
```bash
python main.py
```

It will read `../support_tickets/support_tickets.csv` and write predictions to `../support_tickets/output.csv`.

---

## Data and Corpus

The support corpus (`data/`) and ticket CSVs are **not included** in this repository; they were provided by the hackathon.

Clone the original starter repo to get the necessary files:

```bash
git clone https://github.com/interviewstreet/hackerrank-orchestrate-may26.git
```

Then copy the `code/` directory from **this repository** into that clone, or copy the `data/` and `support_tickets/` folders into your local copy of this project.

---

## Repository Structure

```
support-triage-agent/
├── .gitignore
├── README.md                  # this file
├── code/
│   ├── main.py                # agent entry point
│   ├── README.md              # detailed setup & architecture
│   └── requirements.txt
└── support_tickets/
    └── output.csv             # final predictions from a sample run
```

---

## Architecture Highlights

- **Corpus Loader** – parses Markdown files with YAML front matter, cleans text, infers company from path
- **TF‑IDF Retriever** – company‑aware search with fallback to full corpus; fast and fully deterministic
- **LLM Triage** – structured prompt enforces JSON‑only output and grounds answers in retrieved documents
- **Escalation Logic** – explicit rules for high‑risk, vague, or out‑of‑scope tickets
- **Product Area Normalizer** – maps verbose breadcrumb paths (e.g. “Account Settings > Manage Account”) to short slugs (`community`, `screen`, etc.)

For a full description of the design decisions and limitations, see [`code/README.md`](code/README.md).

---

## Example Output

| pred_status | pred_product_area | pred_response | pred_justification | pred_request_type |
|-------------|------------------|---------------|-------------------|-------------------|
| replied | screen | You can update your certificate name by… | DOC 1: Certifications FAQs provide clear steps to update the name on a certificate. | product_issue |
| escalated | general_support | I’m sorry to hear that your identity has been stolen. This is a high‑risk issue… | Identity theft requires human action and is not directly addressed in the provided documents. | product_issue |
| escalated | general_support | The issue you’re experiencing with Claude not responding… | The issue appears to be a site outage or technical failure, which requires human action and investigation. | bug |

*(from a run of 29 real tickets)*

---

## Limitations & Future Work

- **TF‑IDF** cannot handle synonyms or paraphrasing. A hybrid approach (TF‑IDF + local embeddings) would improve retrieval.
- **Single‑file architecture** – splitting into `retriever.py`, `triage.py`, and `classifier.py` would increase testability.
- **No index caching** – the TF‑IDF matrix is rebuilt on every run; serialising it would speed up repeated executions.
- **Sequential processing** – parallel LLM calls could significantly improve runtime.
- **LLM‑dependent** – the agent requires a working Groq API key; a local model (e.g., via Ollama) would make it fully self‑contained.

---

## License

This project was built for the HackerRank Orchestrate hackathon (May 2026). No specific license is attached – feel free to use it for learning and portfolio purposes.
```

Place this at the root of your repository, alongside your `code/` and `support_tickets/` folders. Good luck with GitHub, and congratulations again on the project!