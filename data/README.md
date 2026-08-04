# Curated Constitution corpus

`raw/` contains four PDFs for a small, reproducible legal-research corpus:

- `constitution_of_india.pdf`: full official Constitution of India
- `constitution_preamble.pdf`: focused early-pages excerpt
- `constitution_fundamental_rights.pdf`: focused Fundamental Rights excerpt
- `constitution_directive_principles.pdf`: focused Directive Principles excerpt

All files originate from the official India Code Constitution PDF. `sources.json` records the source URL and provenance. Run `ingest_directory('data/raw')` to index the corpus into local ChromaDB.

`evaluation/constitution_qa.json` contains four source-attribution checks used by `scripts/evaluate.py`.