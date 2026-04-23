**Assignment-4**

1. Start Neo4j and log in (I reset the password locally during setup).
2. Run:
```
python setup_data.py
python build_kg.py
python auto_test.py > auto_test_final.log
```

KG schema design (why I chose this)
- Nodes:
  - `Regulation`: one node per regulation document.
  - `Article`: one node for each article in the regulation. I store properties `reg_name`, `number`, `category`, and `content` on Article.
  - `Rule`: one node for each extracted rule or requirement inside an article. Rule nodes store `rule_id`, `action`, `art_ref`, `reg_name`, `result`, and `type`.
- Relationships:
  - `(:Regulation)-[:HAS_ARTICLE]->(:Article)` to link regulation to its articles.
  - `(:Article)-[:CONTAINS_RULE]->(:Rule)` to link an article to one or more rules.

Reasons for this design
- I separate `Rule` from `Article` so I can retrieve specific rules and show which article they come from. This makes retrieval more precise when answering questions.
- Keeping `Regulation` helps group articles and show their source document.

Results and checks
- SQLite: the ETL produced the file `ncu_regulations.db` with the parsed articles.
- Neo4j: after building the graph I had many Article nodes and several Rule nodes. Example counts in my run: Articles ≈ 159, Rules ≈ 239. Many articles link to multiple rules.
- I ran `CALL db.schema.visualization()` to show the schema and `MATCH (a:Article)-[:CONTAINS_RULE]->(r:Rule) RETURN id(a), a.reg_name, a.number, count(r)` to find articles with rules.

Screenshots
- `screenshots/schema-overview.png`: schema view from `CALL db.schema.visualization()`.
- `screenshots/article-rules-<node_id>.png`: a sample Article with its Rule nodes (I centered the article and expanded connected rules before saving).

Short reflection
I learned how the sample code builds a KG step by step. The main work was checking the LLM outputs and cleaning them into structured Rule nodes. Fixing small parsing errors and making the loader robust helped the pipeline finish without crashes.