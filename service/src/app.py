"""Демо поиска: python service/src/app.py, затем открыть http://127.0.0.1:8000."""
import sys
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlparse

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from experiments.src.retrieval.dense_search import TextSearch, passages

DATA = root / "data"
SYSTEM = "fusion-0.75"
PAGE = """<!doctype html><meta charset="utf-8"><title>Поиск по MIRACL-RU</title>
<style>body{{font:16px sans-serif;max-width:900px;margin:2em auto}} input{{width:80%;font-size:18px}}
li{{margin:1em 0}} small{{color:#777}}</style>
<form><input name="q" value="{query}" autofocus> <button>Найти</button></form>{results}"""


def results(query: str, search: TextSearch) -> str:
    start = perf_counter()
    hits = search.search(query, 10)
    ms = (perf_counter() - start) * 1000
    items = []
    for doc, (docid, score) in zip(passages(DATA, hits), hits):
        link = "https://ru.wikipedia.org/?curid=" + docid.split("#")[0]
        items.append(
            f'<li><a href="{link}">{escape(doc["title"])}</a> <small>{docid}, {score:.3f}</small>'
            f"<br>{escape(doc['text'])}</li>"
        )
    return f"<p><small>{SYSTEM}, 500 000 абзацев, поиск {ms:.0f} мс</small></p><ol>{''.join(items)}</ol>"


class Handler(BaseHTTPRequestHandler):
    search: TextSearch

    def do_GET(self) -> None:
        query = parse_qs(urlparse(self.path).query).get("q", [""])[0].strip()
        body = PAGE.format(query=escape(query), results=results(query, self.search) if query else "")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body.encode())


if __name__ == "__main__":
    search = TextSearch.from_system(DATA, SYSTEM)
    passages(DATA, search.search("Когда родился Толкин?", 10))
    Handler.search = search
    print("http://127.0.0.1:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
