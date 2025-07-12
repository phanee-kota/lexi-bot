import argparse

from app.retrieval.service import retrieve

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    args = parser.parse_args()
    for item in retrieve(args.query):
        print(f"{item['source']} p.{item['page']} ({item['score']:.3f})\n{item['text'][:300]}\n")
