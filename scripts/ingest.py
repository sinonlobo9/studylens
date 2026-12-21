"""python scripts/ingest.py data/kb/*.md"""

import sys

from studylens.rag.store import ingest_files

if __name__ == "__main__":
    print(f"Indexed {ingest_files(sys.argv[1:])} chunks")
