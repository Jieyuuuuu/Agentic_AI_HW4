"""KG query utilities for Assignment 4.

Public APIs required by auto-test:
- generate_text(messages, max_new_tokens=220)
- get_relevant_articles(question)
- generate_answer(question, rule_results)

Rule fields: rule_id, type, action, result, art_ref, reg_name
"""

import os
from typing import Any

from neo4j import GraphDatabase
from dotenv import load_dotenv

from llm_loader import load_local_llm, get_tokenizer, get_raw_pipeline


# ========== 0) Initialization ==========
load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (
	os.getenv("NEO4J_USER", "neo4j"),
	os.getenv("NEO4J_PASSWORD", "password"),
)

# Ensure no proxy environment variables interfere.
for key in ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
	if key in os.environ:
		del os.environ[key]


try:
	driver = GraphDatabase.driver(URI, auth=AUTH)
	driver.verify_connectivity()
except Exception as e:
	print(f"⚠️ Neo4j connection warning: {e}")
	driver = None


# ========== 1) Public API (query flow order) ==========
# Order: extract_entities -> build_typed_cypher -> get_relevant_articles -> generate_answer

def generate_text(messages: list[dict[str, str]], max_new_tokens: int = 220) -> str:
		"""Run the local model and return generated text."""
	tok = get_tokenizer()
	pipe = get_raw_pipeline()
	if tok is None or pipe is None:
		load_local_llm()
		tok = get_tokenizer()
		pipe = get_raw_pipeline()
	prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
	return pipe(prompt, max_new_tokens=max_new_tokens)[0]["generated_text"].strip()


import json
def extract_entities(question: str) -> dict[str, Any]:
	"""Parse a question into structured search terms.

	Returns a dict with keys: question_type, subject_terms, aspect, keywords.
	"""
	prompt = f"""
	Extract intent from the question for retrieval.

	Question: {question}

	Output one JSON object with keys: question_type, subject_terms, aspect, keywords.
	"""
	try:
		response = generate_text([
			{"role": "system", "content": "Extract question intent as JSON. Output only the JSON object."},
			{"role": "user", "content": prompt}
		], max_new_tokens=200)
		start = response.find('{')
		end = response.rfind('}')
		if start != -1 and end != -1:
			js = json.loads(response[start:end+1])
			return {
				"question_type": js.get("question_type", "general"),
				"subject_terms": js.get("subject_terms", []),
				"aspect": js.get("aspect", "general"),
				"keywords": js.get("keywords", [])
			}
	except Exception as e:
		print("Error extracting entities:", e)
	return {
		"question_type": "general",
		"subject_terms": [question],
		"aspect": "general",
		"keywords": []
	}


def build_typed_cypher(entities: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
	"""Return typed and broad Cypher queries plus parameters."""
	kw = entities.get("keywords", [])
	if not kw:
		kw = entities.get("subject_terms", [])

	# Build a fulltext query safely as a parameter to avoid quote/syntax issues.
	terms = [str(k).strip() for k in kw if str(k).strip()]
	search_query = " OR ".join([f'"{t}"' for t in terms]) if terms else '""'

	cypher_typed = """
	CALL db.index.fulltext.queryNodes('rule_idx', $q) YIELD node AS r, score
	WHERE score > 0.0
	RETURN r, score
	ORDER BY score DESC LIMIT 15
	"""

	cypher_broad = """
	CALL db.index.fulltext.queryNodes('article_content_idx', $q) YIELD node AS a, score
	MATCH (a)-[:CONTAINS_RULE]->(r:Rule)
	RETURN r, score * 0.5 AS score
	ORDER BY score DESC LIMIT 15
	"""

	return cypher_typed, cypher_broad, {"q": search_query}


def get_relevant_articles(question: str) -> list[dict[str, Any]]:
	"""Run typed and broad retrieval and return merged rules."""
	if driver is None:
		return []
		
	entities = extract_entities(question)
	typed_cql, broad_cql, params = build_typed_cypher(entities)
	
	results = []
	seen = set()
	with driver.session() as session:
		try:
			typed_results = session.run(typed_cql, **params)
			for r in typed_results:
				rule = dict(r["r"])
				rid = rule.get("rule_id")
				if rid not in seen:
					results.append(rule)
					seen.add(rid)
		except Exception as e:
			print("Error running typed cypher:", e)
			
		if len(results) < 5:
			try:
				broad_results = session.run(broad_cql, **params)
				for r in broad_results:
					rule = dict(r["r"])
					rid = rule.get("rule_id")
					if rid not in seen:
						results.append(rule)
						seen.add(rid)
			except Exception as e:
				print("Error running broad cypher:", e)

	return results[:8]


def generate_answer(question: str, rule_results: list[dict[str, Any]]) -> str:
	"""Generate a concise, grounded answer using retrieved rules only."""
	if not rule_results:
		return "No matching regulations found."

	evidence_lines = []
	for r in rule_results[:5]:
		action = r.get("action", "")
		result = r.get("result", "")
		art_ref = r.get("art_ref", "")
		reg_name = r.get("reg_name", "")
		evidence_lines.append(f"- {art_ref} ({reg_name}): {action} -> {result}")

	evidence = "\n".join(evidence_lines)

	prompt = f"""
	Provide a concise answer to the question using only the retrieved regulations.

	Question: {question}

	Retrieved Regulations:
	{evidence}

	Instructions:
	1) Answer directly from the retrieved text.
	2) Cite source article(s).
	3) Do not add external information.

	Answer:
	"""

	return generate_text([
		{"role": "system", "content": "Answer using provided regulations only."},
		{"role": "user", "content": prompt}
	], max_new_tokens=200)


def main() -> None:
	"""Interactive CLI (provided scaffold)."""
	if driver is None:
		return

	load_local_llm()

	print("=" * 50)
	print("NCU Regulation Assistant")
	print("=" * 50)
	print("Try: 'What is the penalty for forgetting student ID?'")
	print("Type 'exit' to quit.\n")

	while True:
		try:
			user_q = input("\nUser: ").strip()
			if not user_q:
				continue
			if user_q.lower() in {"exit", "quit"}:
				print("👋 Bye!")
				break

			results = get_relevant_articles(user_q)
			answer = generate_answer(user_q, results)
			print(answer)

		except KeyboardInterrupt:
			print("\n👋 Bye!")
			break
		except NotImplementedError as e:
			print(f"⚠️ {e}")
			break
		except Exception as e:
			print(f"❌ Error: {e}")

	driver.close()


if __name__ == "__main__":
	main()

