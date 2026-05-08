import os
import re
import yaml
import csv
import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

# ---------------------------------------------------------------------------
# 1. LOAD CORPUS
# ---------------------------------------------------------------------------
def load_corpus(data_dir="../data"):
    articles = []
    data_path = Path(data_dir)
    for md_file in data_path.rglob("*.md"):
        raw = md_file.read_text(encoding="utf-8")
        front_match = re.match(r"^---\n(.*?)\n---\n", raw, re.DOTALL)
        front_matter = {}
        if front_match:
            try:
                front_matter = yaml.safe_load(front_match.group(1))
            except yaml.YAMLError:
                pass
        body = re.sub(r"^---\n.*?\n---\n", "", raw, flags=re.DOTALL).strip()
        # Clean Markdown a bit
        body_clean = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", body)   # links
        body_clean = re.sub(r"[#*>`_~|-]", " ", body_clean)
        body_clean = re.sub(r"\s+", " ", body_clean).strip()
        # Infer company from path
        path_lower = str(md_file).lower()
        company = "Unknown"
        if "claude" in path_lower:
            company = "Claude"
        elif "hackerrank" in path_lower:
            company = "HackerRank"
        elif "visa" in path_lower:
            company = "Visa"
        articles.append({
            "id": front_matter.get("article_id", md_file.stem),
            "title": front_matter.get("title", md_file.stem),
            "company": company,
            "breadcrumbs": front_matter.get("breadcrumbs", []),
            "text": body_clean
        })
    return articles

# ---------------------------------------------------------------------------
# 2. TF‑IDF INDEX (lightning fast)
# ---------------------------------------------------------------------------
def build_tfidf_index(articles):
    """Fit vectorizer on title + crumbs + first 500 chars of body."""
    texts = []
    for a in articles:
        # Use title + breadcrumbs + snippet for indexing
        snippet = a["text"][:500]
        composite = f"{a['title']} {' '.join(a['breadcrumbs'])} {snippet}"
        texts.append(composite)
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(texts)
    return vectorizer, tfidf_matrix

def search_tfidf(query, articles, vectorizer, tfidf_matrix,
                 top_k=5, company_filter=None):
    """Search with TF-IDF. If company is known, restrict to that company first."""
    
    # If company is known, try company-specific search first
    if company_filter and company_filter != "None":
        # Filter indices for this company
        company_indices = [i for i, a in enumerate(articles) 
                          if a["company"].lower() == company_filter.lower()]
        
        if company_indices:
            # Get submatrix for this company
            company_tfidf = tfidf_matrix[company_indices]
            query_vec = vectorizer.transform([query])
            scores = cosine_similarity(query_vec, company_tfidf).flatten()
            
            # If the best company-specific score is decent, use it
            if max(scores) > 0.05:  # At least some relevance
                top_local = scores.argsort()[::-1][:top_k]
                return [articles[company_indices[i]] for i in top_local]
            # Otherwise fall through to full search
    
    # Full search across all companies
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    # Small boost for company match
    if company_filter and company_filter != "None":
        for i, a in enumerate(articles):
            if a["company"].lower() == company_filter.lower():
                scores[i] *= 1.2
    
    top_indices = scores.argsort()[::-1][:top_k]
    return [articles[i] for i in top_indices]

# ---------------------------------------------------------------------------
# 3. BUILD SEARCH QUERY (combine subject + issue)
# ---------------------------------------------------------------------------
def build_query(row):
    parts = []
    
    company = row.get("Company", "").strip()
    subject = row.get("Subject", "").strip()
    issue = row.get("Issue", "").strip()
    
    # Add company context hints
    if company == "HackerRank":
        parts.append("HackerRank test assessment candidate")
    elif company == "Claude":
        parts.append("Claude Anthropic conversation chat")
    elif company == "Visa":
        parts.append("Visa card payment traveler cheque")
    
    # Subject usually has the key question
    if subject:
        parts.extend([subject] * 2)
    
    # Full issue
    if issue:
        parts.append(issue)
    
    return " ".join(parts) if parts else ""

# ---------------------------------------------------------------------------
# 4. LLM TRIAGE (compact prompt)
# ---------------------------------------------------------------------------
def triage_ticket(issue, company, subject, retrieved_articles):

    # Truncate very long issues to avoid overflowing the model
    if len(issue) > 500:
        issue = issue[:500] + "... [truncated]"

    # Build a tiny context (top 3 docs, ≤300 chars each)
    snippets = []
    for i, art in enumerate(retrieved_articles[:5]):
        snippet = art["text"][:500].replace("\n", " ")
        snippets.append(
            f"DOC {i+1}: {art['title']} [{art['company']}] "
            f"Category: {' > '.join(art['breadcrumbs'])} "
            f"Text: {snippet}"
        )
    context = "\n".join(snippets)

    prompt = f"""You are a support triage agent. Analyze the support ticket using ONLY the documents below.

RULES:
- If one of the documents clearly addresses the issue → status "replied", write a helpful response quoting specific steps/URLs/phone numbers. CRITICAL: You MUST set product_area to the EXACT breadcrumbs from that document (copy them verbatim, e.g. "Account Settings > Manage Account"). Never use "General" if a document has breadcrumbs.
- If the issue is high‑risk (fraud, billing, account access, site outage) or requires human action → status "escalated". For site outages and technical failures, set request_type to "bug".
- If the question is completely unrelated to the products (e.g., movie trivia, casual chat, spam) → status "replied", request_type "invalid". IMPORTANT: Questions about enterprise processes (infosec, procurement, legal, compliance) that require human review are NOT invalid — they should be ESCALATED with request_type "product_issue".
- Cite specific steps/URLs/phone numbers from the documents if replying.
- Even for high-risk issues (lost/stolen items, fraud, etc.), if the documents contain clear, actionable steps (phone numbers, URLs, procedures), reply with those steps instead of escalating. Only escalate if the documents say "contact support" without providing specifics.
- If the ticket is only a thank-you or gratitude message with no actual question → status "replied", request_type "invalid", response "Happy to help".

DOCUMENTS:
{context}

TICKET:
Company: {company}
Subject: {subject}
Issue: {issue}

Output ONLY a valid JSON object (no markdown):
{{
  "status": "replied" or "escalated",
  "product_area": "most relevant category from docs, e.g. 'Account Settings > Manage Account', else 'General'",
  "response": "grounded reply or escalation message",
  "justification": "short explanation referencing docs or escalation reason",
  "request_type": "Use 'product_issue' for how-to questions, troubleshooting, and usage guidance. Use 'feature_request' ONLY when the user asks for a NEW feature that doesn't exist. Use 'bug' for broken functionality/outages. Use 'invalid' for out-of-scope questions."
}}
JSON:"""

    # TRY a few model names until one works
    models_to_try = [
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "openai/gpt-oss-120b"
    ]
    response = None
    for model in models_to_try:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Output only valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=800,  # much smaller
            )
            break
        except Exception as e:
            print(f"  Model {model} failed: {e}")
            continue

    if response is None:
        return {
            "status": "escalated",
            "product_area": "General",
            "response": "Our automated system is temporarily unavailable. A human agent will assist you shortly.",
            "justification": "All free LLM models failed to respond.",
            "request_type": "invalid"
        }

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    # Try to find a JSON object if the output has extra text
    json_match = re.search(r'\{.*\}', raw, re.DOTALL)
    if json_match:
        raw = json_match.group(0)

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "status": "escalated",
            "product_area": "General",
            "response": "Unable to process automatically. A human agent will follow up.",
            "justification": "LLM output parse error.",
            "request_type": "invalid"
        }

def normalize_product_area(raw_area):
    """Map verbose LLM product areas to short slugs matching expected format."""
    mapping = {
        "screen": "screen",
        "managing tests": "screen",
        "invite candidates": "screen",
        "privacy": "privacy",
        "conversation management": "conversation_management",
        "conversation": "conversation_management",
        "community": "community",
        "account settings": "community",
        "manage account": "community",
        "travel support": "travel_support",
        "traveller": "travel_support",
        "travel": "travel_support",
        "general support": "general_support",
        "consumer support": "general_support",
        "general": "general_support",
    }
    raw_lower = raw_area.lower()
    for key, value in mapping.items():
        if key in raw_lower:
            return value
    return "general_support"

# ---------------------------------------------------------------------------
# 5. PROCESS THE SAMPLE CSV & WRITE OUTPUT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading corpus and building TF‑IDF index...")
    articles = load_corpus()
    vec, mat = build_tfidf_index(articles)
    print("Ready.\n")

    input_path = "../support_tickets/support_tickets.csv"
    output_path = "../support_tickets/output.csv"

    with open(input_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8", newline="") as f_out:

        reader = csv.DictReader(f_in)
        fieldnames = reader.fieldnames + [
            "pred_status", "pred_product_area", "pred_response",
            "pred_justification", "pred_request_type"
        ]
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            q = build_query(row)
            docs = search_tfidf(
                q, articles, vec, mat,
                top_k=5,                                      # broader search
                company_filter=row.get("Company", "None")
            )
            result = triage_ticket(
                row["Issue"], row["Company"], row.get("Subject", ""), docs   # ✅ exact headers
            )

            if not result.get("response") or result["response"].strip() == "":
                if result["status"] == "escalated":
                    result["response"] = "This issue requires human attention. A support agent will follow up with you shortly."
                else:
                    result["response"] = "We were unable to process your request automatically. A support agent will assist you."

            # Add predictions to the row
            row["pred_status"] = result["status"]
            row["pred_product_area"] = normalize_product_area(result["product_area"])
            row["pred_response"] = result["response"]
            row["pred_justification"] = result["justification"]
            row["pred_request_type"] = result["request_type"]

            writer.writerow(row)
            print(f"Processed: {row['Issue'][:60]}... -> {result['status']}/{result['request_type']}")
    print(f"\nOutput written to {output_path}")
    print("Compare 'pred_*' columns with the original 'Response', 'Product Area', 'Status', 'Request Type'")
    print(f"\nQuery: {q[:100]}")
    print(f"Top doc companies: {[d['company'] for d in docs]}")
    print(f"Top doc titles: {[d['title'][:50] for d in docs]}")