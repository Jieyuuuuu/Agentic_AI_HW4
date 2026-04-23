"""KG builder for Assignment 4.

Graph schema (fixed): (Regulation)-[:HAS_ARTICLE]->(Article)-[:CONTAINS_RULE]->(Rule)
Article fields: number, content, reg_name, category
Rule fields: rule_id, type, action, result, art_ref, reg_name
Fulltext indexes: article_content_idx, rule_idx
SQLite file: ncu_regulations.db
"""

import os
import sqlite3
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase

USE_LLM = True
try:
    from llm_loader import load_local_llm, get_tokenizer, get_raw_pipeline
except Exception:
    # Fallback when HF stack is missing.
    USE_LLM = False
    def load_local_llm(*args, **kwargs):
        print("LLM unavailable; using fallback extractor.")
    get_tokenizer = lambda *a, **k: None
    get_raw_pipeline = lambda *a, **k: None

def generate_text(messages: list[dict[str, str]], max_new_tokens: int = 500) -> str:
    from query_system import generate_text as qt
    return qt(messages, max_new_tokens)


# ========== 0) Initialization ==========
load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (
    os.getenv("NEO4J_USER", "neo4j"),
    os.getenv("NEO4J_PASSWORD", "password"),
)


import json
import re

def extract_entities(article_number: str, reg_name: str, content: str) -> dict[str, Any]:
    """Extract structured rules from an article.

    Returns: {"rules": [{"type","action","result"}, ...]}
    """
    # If LLM available, use it; keep prompt size bounded.
    if USE_LLM:
        # Keep prompt size bounded so full pipeline can finish on CPU-only setups.
        truncated_content = (content or "")[:1200]
        prompt = f"""
        Extract structured rules from this university regulation article.
        
        Article: {article_number} ({reg_name})
        Content: {truncated_content}
        
        For each rule, identify:
        1. type: What kind of rule? (eligibility/penalty/requirement/timeline/condition/definition)
        2. action: What triggers this rule or what is the subject doing?
        3. result: What is the consequence, requirement, or definition?
        
        Output exactly as a JSON array of {{type, action, result}} objects.
        Do not output any markdown formatting, just the raw JSON array.
        """
        try:
            response = generate_text([
                {"role": "system", "content": "You are a data extractor. Output only valid JSON arrays."},
                {"role": "user", "content": prompt}
            ], max_new_tokens=180)

            # Extract JSON array from model text
            start = response.find('[')
            end = response.rfind(']')
            if start != -1 and end != -1:
                json_str = response[start:end+1]
                rules = json.loads(json_str)
                if isinstance(rules, list):
                    cleaned_rules = []
                    for r in rules:
                        if not isinstance(r, dict):
                            continue
                        action = str(r.get("action", "")).strip()
                        result = str(r.get("result", "")).strip()
                        typ = str(r.get("type", "unknown")).strip() or "unknown"
                        if action and result:
                            cleaned_rules.append({
                                "type": typ,
                                "action": action,
                                "result": result,
                            })
                    # Only accept LLM output when it yields usable rules.
                    if cleaned_rules:
                        return {"rules": cleaned_rules}
        except Exception as e:
            print(f"Error extracting from {article_number}: {e}")
        # Fall back to simple heuristic extraction on failure
    # Deterministic fallback: simple sentence-based heuristic using modal keywords.
    kws = [
        "應", "不得", "須", "應於", "罰", "應予", "不得為",
        "shall", "must", "required", "requirement", "prohibited", "may not", "penalty"
    ]
    sents = re.split(r"[。；；\n]+", content or "")
    rules = []
    for s in sents:
        s = s.strip()
        if not s:
            continue
        lower_s = s.lower()
        if any(k in s for k in kws[:7]) or any(k in lower_s for k in kws[7:]):
            rules.append({
                "type": "requirement",
                "action": s,
                "result": s
            })
    # Ensure at least one extract for article-level grounding when no modal sentence is found.
    if not rules and sents:
        first = sents[0].strip()
        if first:
            rules.append({
                "type": "definition",
                "action": first,
                "result": first,
            })
    return {"rules": rules}


def build_fallback_rules(article_number: str, content: str) -> list[dict[str, str]]:
    """Placeholder for optional deterministic fallback rules."""
    return []


# SQLite tables used:
# - regulations(reg_id, name, category)
# - articles(reg_id, article_number, content)


def build_graph() -> None:
    """Build KG from SQLite into Neo4j using the fixed assignment schema."""
    sql_conn = sqlite3.connect("ncu_regulations.db")
    cursor = sql_conn.cursor()
    driver = GraphDatabase.driver(URI, auth=AUTH)

    # Optional: warm up local LLM (no-op if unavailable)
    load_local_llm()

    with driver.session() as session:
        # Clear existing graph data before rebuilding.
        session.run("MATCH (n) DETACH DELETE n")

        # 1) Read regulations and create Regulation nodes.
        cursor.execute("SELECT reg_id, name, category FROM regulations")
        regulations = cursor.fetchall()
        reg_map: dict[int, tuple[str, str]] = {}

        for reg_id, name, category in regulations:
            reg_map[reg_id] = (name, category)
            session.run(
                "MERGE (r:Regulation {id:$rid}) SET r.name=$name, r.category=$cat",
                rid=reg_id,
                name=name,
                cat=category,
            )

        # 2) Read articles and create Article + HAS_ARTICLE.
        cursor.execute("SELECT reg_id, article_number, content FROM articles")
        articles = cursor.fetchall()

        for reg_id, article_number, content in articles:
            reg_name, reg_category = reg_map.get(reg_id, ("Unknown", "Unknown"))
            session.run(
                """
                MATCH (r:Regulation {id: $rid})
                CREATE (a:Article {
                    number:   $num,
                    content:  $content,
                    reg_name: $reg_name,
                    category: $reg_category
                })
                MERGE (r)-[:HAS_ARTICLE]->(a)
                """,
                rid=reg_id,
                num=article_number,
                content=content,
                reg_name=reg_name,
                reg_category=reg_category,
            )

        # 3) Create full-text index on Article content.
        session.run(
            """
            CREATE FULLTEXT INDEX article_content_idx IF NOT EXISTS
            FOR (a:Article) ON EACH [a.content]
            """
        )

        rule_counter = 0

        print(f"Extracting rules from {len(articles)} articles...")
        for i, (reg_id, article_number, content) in enumerate(articles, 1):
            print(f"[{i}/{len(articles)}] Extracting rules from {article_number} ({reg_map.get(reg_id, ('Unknown', 'Unknown'))[0]})")
            reg_name, _ = reg_map.get(reg_id, ("Unknown", "Unknown"))
            extracted = extract_entities(article_number, reg_name, content)
            
            for idx, rule in enumerate(extracted.get("rules", [])):
                action = rule.get("action", "").strip()
                result = rule.get("result", "").strip()
                typ = rule.get("type", "unknown").strip()
                if not action or not result:
                    continue
                
                rule_id = f"rule_{reg_id}_{article_number.replace(' ', '_')}_{idx}"
                session.run(
                    """
                    MATCH (a:Article {number: $art_num, reg_name: $reg_name})
                    CREATE (r:Rule {
                        rule_id: $rid,
                        type: $type,
                        action: $action,
                        result: $result,
                        art_ref: $art_num,
                        reg_name: $reg_name
                    })
                    MERGE (a)-[:CONTAINS_RULE]->(r)
                    """,
                    art_num=article_number,
                    reg_name=reg_name,
                    rid=rule_id,
                    type=typ,
                    action=action,
                    result=result
                )
                rule_counter += 1
                
        print(f"Created {rule_counter} rules.")

        # 4) Create full-text index on Rule fields.
        session.run(
            """
            CREATE FULLTEXT INDEX rule_idx IF NOT EXISTS
            FOR (r:Rule) ON EACH [r.action, r.result]
            """
        )

        # 5) Coverage audit (provided scaffold).
        coverage = session.run(
            """
            MATCH (a:Article)
            OPTIONAL MATCH (a)-[:CONTAINS_RULE]->(r:Rule)
            WITH a, count(r) AS rule_count
            RETURN count(a) AS total_articles,
                   sum(CASE WHEN rule_count > 0 THEN 1 ELSE 0 END) AS covered_articles,
                   sum(CASE WHEN rule_count = 0 THEN 1 ELSE 0 END) AS uncovered_articles
            """
        ).single()

        total_articles = int((coverage or {}).get("total_articles", 0) or 0)
        covered_articles = int((coverage or {}).get("covered_articles", 0) or 0)
        uncovered_articles = int((coverage or {}).get("uncovered_articles", 0) or 0)

        print(
            f"[Coverage] covered={covered_articles}/{total_articles}, "
            f"uncovered={uncovered_articles}"
        )

    driver.close()
    sql_conn.close()


if __name__ == "__main__":
    build_graph()
