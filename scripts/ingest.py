import argparse

from app.retrieval.service import ingest_pdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a legal PDF into LexiBot.")
    parser.add_argument("path")
    args = parser.parse_args()
    print(f"Stored {ingest_pdf(args.path)} chunks.")
