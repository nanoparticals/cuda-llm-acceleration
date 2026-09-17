#!/usr/bin/env python3
"""Read local PDFs without OCR/network. Page numbers are always 1-based."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys

DEFAULT_ROOT = str(Path(__file__).resolve().parents[1] / "books")


def emit(value, output=None):
    payload = json.dumps(value, ensure_ascii=False, indent=2)
    if output:
        Path(output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def reader(path):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("Missing pypdf; install it in the chosen Python environment.") from exc
    return PdfReader(str(path))


def outline_items(pdf):
    items = []

    def visit(nodes, depth=0):
        for node in nodes:
            if isinstance(node, list):
                visit(node, depth + 1)
                continue
            try:
                page = pdf.get_destination_page_number(node)
                items.append({"title": str(node.title), "pdf_page": page + 1 if page is not None else None,
                              "depth": depth})
            except Exception:
                items.append({"title": str(getattr(node, "title", node)), "pdf_page": None, "depth": depth})
    visit(pdf.outline)
    return items


def quality(text):
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 20:
        return "little_or_no_text_render_to_verify"
    # Heuristic only: older Chinese PDFs can map glyphs to unrelated scripts.
    ordinary = sum(ord(c) < 128 or 0x2E80 <= ord(c) <= 0x9FFF or
                   0xFF00 <= ord(c) <= 0xFFEF or 0x2000 <= ord(c) <= 0x206F for c in chars)
    return "suspect_encoding_render_to_verify" if ordinary / len(chars) < 0.75 else "text_available_unverified"


def pages_from_spec(spec, count):
    result = set()
    for part in spec.split(","):
        bounds = part.strip().split("-")
        if len(bounds) not in (1, 2) or not all(x.isdigit() for x in bounds):
            raise ValueError("Pages must be 1-based numbers/ranges, e.g. 11-13,95.")
        start, end = int(bounds[0]), int(bounds[-1])
        if not 1 <= start <= end <= count:
            raise ValueError(f"Invalid page range {part}; PDF contains {count} pages.")
        result.update(range(start, end + 1))
    return sorted(result)


def choose(books, query):
    exact = [p for p in books if p.name == query]
    matches = exact or [p for p in books if query.casefold() in p.name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Book must match exactly one filename; matches: {[p.name for p in matches]}")
    return matches[0]


def inventory(books):
    result = []
    for path in books:
        try:
            pdf = reader(path)
            count = len(pdf.pages)
            sample_indices = sorted({0, min(1, count-1), count//4, count//2, 3*count//4, count-1}) if count else []
            samples = []
            for i in sample_indices:
                try:
                    text = pdf.pages[i].extract_text() or ""
                    samples.append({"pdf_page": i+1, "characters": len(text), "quality": quality(text)})
                except Exception as exc:
                    samples.append({"pdf_page": i+1, "error": str(exc)})
            result.append({"filename": path.name, "bytes": path.stat().st_size,
                           "pages": count, "sampled_text_quality": samples, "outline": outline_items(pdf)})
        except Exception as exc:
            result.append({"filename": path.name, "error": str(exc)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("CUDA_LLM_BOOKS_ROOT", DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="Sample text quality and collect complete bookmarks")
    inv.add_argument("--output")
    search = sub.add_parser("search", help="Search bookmarks; optionally specified body pages")
    search.add_argument("--query", required=True)
    search.add_argument("--book")
    search.add_argument("--text", action="store_true")
    search.add_argument("--pages", help="Required with --text; bounded page ranges")
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--output")
    read = sub.add_parser("read", help="Extract requested page text with quality warning")
    read.add_argument("--book", required=True)
    read.add_argument("--pages", required=True)
    read.add_argument("--output")
    render = sub.add_parser("render", help="Render requested pages to PNG; no OCR")
    render.add_argument("--book", required=True)
    render.add_argument("--pages", required=True)
    render.add_argument("--out-dir", required=True)
    render.add_argument("--scale", type=float, default=1.5)
    args = parser.parse_args()
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Library not found: {root}. Set --root or CUDA_LLM_BOOKS_ROOT.")
    books = sorted(root.glob("*.pdf"))
    try:
        if args.command == "inventory":
            emit({"root": str(root), "page_numbering": "1-based PDF page; not printed page",
                  "books": inventory(books)}, args.output)
            return
        if args.command == "search":
            if not args.query.strip() or args.limit < 1:
                raise ValueError("Query must be nonempty and limit must be positive.")
            if args.text and (not args.book or not args.pages):
                raise ValueError("Text search requires --book and --pages to keep extraction bounded.")
            selected = [choose(books, args.book)] if args.book else books
            terms = [t.casefold() for t in args.query.split()]
            hits, warnings = [], []
            for path in selected:
                pdf = reader(path)
                for item in outline_items(pdf):
                    score = sum(t in item["title"].casefold() for t in terms)
                    if score:
                        hits.append({"filename": path.name, "kind": "bookmark", "score": score, **item})
                if args.text:
                    for page in pages_from_spec(args.pages, len(pdf.pages)):
                        body = pdf.pages[page-1].extract_text() or ""
                        state = quality(body)
                        if state != "text_available_unverified":
                            warnings.append({"filename": path.name, "pdf_page": page, "quality": state})
                        folded = body.casefold()
                        score = sum(t in folded for t in terms)
                        if score:
                            first = min(folded.find(t) for t in terms if t in folded)
                            hits.append({"filename": path.name, "kind": "body", "pdf_page": page,
                                         "score": score, "quality": state,
                                         "excerpt": body[max(0, first-100):first+450]})
            hits.sort(key=lambda x: (-x["score"], x["filename"], x.get("pdf_page") or 0))
            emit({"query": args.query, "match": "OR across whitespace-separated terms",
                  "hits": hits[:args.limit], "total_hits": len(hits), "warnings": warnings,
                  "note": "No hits does not prove absence: scans/encoding need rendering; bookmarks only unless --text."}, args.output)
            return
        path = choose(books, args.book)
        pdf = reader(path)
        pages = pages_from_spec(args.pages, len(pdf.pages))
        if args.command == "read":
            data = []
            for page in pages:
                body = pdf.pages[page-1].extract_text() or ""
                data.append({"pdf_page": page, "quality": quality(body), "text": body})
            emit({"filename": path.name, "pages": data}, args.output)
        else:
            if not 0 < args.scale <= 4:
                raise ValueError("Render scale must be >0 and <=4.")
            try:
                import pypdfium2 as pdfium
            except ImportError as exc:
                raise ValueError("Rendering requires pypdfium2 in this Python environment.") from exc
            destination = Path(args.out_dir).resolve()
            destination.mkdir(parents=True, exist_ok=True)
            rendered = []
            document = pdfium.PdfDocument(str(path))
            try:
                for number in pages:
                    target = destination / f"{path.stem}-p{number:04d}.png"
                    page = document[number-1]
                    bitmap = page.render(scale=args.scale)
                    try:
                        bitmap.to_pil().save(target)
                    finally:
                        bitmap.close()
                        page.close()
                    rendered.append(str(target))
            finally:
                document.close()
            emit({"filename": path.name, "rendered": rendered, "note": "Inspect images; no OCR performed."})
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
