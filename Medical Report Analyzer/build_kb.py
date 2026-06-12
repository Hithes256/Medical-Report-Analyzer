"""
build_kb.py — CLI utility to ingest medical PDFs/TXT/Markdown
into the persistent FAISS knowledge base.

Usage:
    # Add a single file
    python build_kb.py add data/medical_guidelines.pdf --category guidelines

    # Add all PDFs in a directory
    python build_kb.py add data/ --category reference

    # List indexed documents
    python build_kb.py list

    # Remove a document by its MD5 hash
    python build_kb.py remove <md5>

    # Test a retrieval query
    python build_kb.py query "what is the normal range for hemoglobin"
"""

import argparse
import sys
import os
import json
from pathlib import Path

# Make sure we resolve from the script's directory
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)

from utils import extract_text, compute_md5, format_file_size
from rag_engine import RAGRetriever

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def cmd_add(args):
    """Add a file or directory of files to the knowledge base."""
    retriever = RAGRetriever()
    path      = Path(args.path)
    category  = args.category or "general"

    # Collect files
    if path.is_dir():
        files = [f for f in path.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS]
    elif path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
        files = [path]
    else:
        print(f"❌ Path not found or unsupported type: {path}")
        sys.exit(1)

    if not files:
        print("⚠️  No supported files found.")
        return

    print(f"\n📚 Ingesting {len(files)} file(s) into Knowledge Base...\n")

    added = skipped = errors = 0

    for i, fp in enumerate(files, 1):
        size = format_file_size(fp.stat().st_size)
        print(f"[{i}/{len(files)}] {fp.name} ({size})")

        try:
            md5    = compute_md5(str(fp))
            text   = extract_text(str(fp))

            if not text.strip():
                print(f"   ⚠️  Empty text extracted, skipping.")
                errors += 1
                continue

            result = retriever.add_to_kb(
                text     = text,
                filename = fp.name,
                file_md5 = md5,
                category = category,
            )

            if result == -1:
                print(f"   ⏭️  Duplicate — already indexed.")
                skipped += 1
            else:
                print(f"   ✅ Added {result} chunks (category: {category})")
                added += 1

        except Exception as e:
            print(f"   ❌ Error: {e}")
            errors += 1

    print(f"\n─── Summary ───────────────────────────────")
    print(f"  Added  : {added}")
    print(f"  Skipped: {skipped} (duplicates)")
    print(f"  Errors : {errors}")
    stats = retriever.kb_stats()
    print(f"  Total KB: {stats['total_chunks']} chunks across {stats['total_documents']} docs")
    print("─────────────────────────────────────────\n")


def cmd_list(args):
    """List all documents in the knowledge base."""
    retriever = RAGRetriever()
    stats     = retriever.kb_stats()
    manifest  = stats.get("manifest", {})

    if not manifest:
        print("📂 Knowledge base is empty.")
        return

    print(f"\n{'─'*70}")
    print(f"  {'FILENAME':<30} {'CATEGORY':<15} {'CHUNKS':>6}  {'ADDED'}")
    print(f"{'─'*70}")

    for md5, info in manifest.items():
        ts = info.get("timestamp", "")[:10]
        print(
            f"  {info['filename'][:29]:<30} "
            f"{info['category'][:14]:<15} "
            f"{info['chunks']:>6}  "
            f"{ts}  "
            f"[md5: {md5[:8]}...]"
        )

    print(f"{'─'*70}")
    print(f"  Total: {stats['total_documents']} document(s), {stats['total_chunks']} chunks\n")


def cmd_remove(args):
    """Remove a document from the knowledge base by its MD5."""
    retriever = RAGRetriever()
    md5       = args.md5

    # Support partial MD5 match
    manifest = retriever.kb_stats().get("manifest", {})
    matches  = [k for k in manifest if k.startswith(md5)]

    if not matches:
        print(f"❌ No document found with MD5 starting with '{md5}'")
        sys.exit(1)
    if len(matches) > 1:
        print(f"❌ Ambiguous MD5 prefix — {len(matches)} matches found. Use more characters.")
        sys.exit(1)

    full_md5 = matches[0]
    fname    = manifest[full_md5]["filename"]

    confirm = input(f"Remove '{fname}' [md5: {full_md5[:12]}...]? (y/N): ")
    if confirm.lower() != "y":
        print("Aborted.")
        return

    success = retriever.remove_from_kb(full_md5)
    if success:
        print(f"✅ '{fname}' removed from knowledge base.")
    else:
        print(f"❌ Removal failed.")


def cmd_query(args):
    """Test a retrieval query against the knowledge base."""
    retriever = RAGRetriever()

    if not retriever.kb_index.is_ready():
        print("⚠️  Knowledge base is empty. Add documents first.")
        return

    query   = args.query
    top_k   = args.top_k or 3
    context = retriever.kb_index.search(query, top_k=top_k)

    print(f"\n🔍 Query: \"{query}\"\n")
    print(f"Top {top_k} results:\n{'─'*60}")

    if not context:
        print("No results above similarity threshold.")
        return

    for i, r in enumerate(context, 1):
        src   = r["metadata"].get("source", "unknown")
        score = r["score"]
        print(f"[{i}] Source: {src}  (score: {score:.4f})")
        print(f"    {r['text'][:300]}...")
        print()


def cmd_stats(args):
    """Print knowledge base statistics."""
    retriever = RAGRetriever()
    stats     = retriever.kb_stats()
    print(json.dumps(stats, indent=2, default=str))


# ─── CLI Entry Point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Medical Analyzer — Knowledge Base CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command")

    # add
    p_add = subparsers.add_parser("add", help="Add file(s) to the knowledge base")
    p_add.add_argument("path",     help="File or directory path")
    p_add.add_argument("--category", default="general", help="Document category tag")
    p_add.set_defaults(func=cmd_add)

    # list
    p_list = subparsers.add_parser("list", help="List indexed documents")
    p_list.set_defaults(func=cmd_list)

    # remove
    p_rm = subparsers.add_parser("remove", help="Remove a document by MD5")
    p_rm.add_argument("md5", help="MD5 hash (or prefix) of the document to remove")
    p_rm.set_defaults(func=cmd_remove)

    # query
    p_q = subparsers.add_parser("query", help="Test a retrieval query")
    p_q.add_argument("query", help="Query string")
    p_q.add_argument("--top_k", type=int, default=3, help="Number of results (default: 3)")
    p_q.set_defaults(func=cmd_query)

    # stats
    p_stats = subparsers.add_parser("stats", help="Show KB statistics as JSON")
    p_stats.set_defaults(func=cmd_stats)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
