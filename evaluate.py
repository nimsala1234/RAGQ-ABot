"""Evaluate retrieval against manually labelled physical PDF pages."""
import argparse, csv, time
from pathlib import Path
from statistics import mean
from ingest import extract_chunks
from retriever import Retriever
from generator import generate, eligible_hits, CITATION, NO_ANSWER


def page_metrics(hits, expected):
    predicted = {h.chunk.page for h in hits}
    if not expected:
        raise ValueError('At least one relevant page is required for retrieval metrics.')
    overlap = len(predicted & expected)
    return (overlap / len(predicted) if predicted else 0.0, overlap / len(expected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf', default='data/handbook.pdf')
    p.add_argument('--questions', default='evaluation/questions.csv')
    p.add_argument('--backend', choices=['tfidf','dense'], default='tfidf')
    p.add_argument('--output', default='evaluation/results.csv')
    p.add_argument('--generate', action='store_true', help='Also generate answers using local Ollama.')
    p.add_argument('--model', default='llama3.2')
    p.add_argument('--threshold', type=float, default=None)
    args = p.parse_args()
    threshold = args.threshold if args.threshold is not None else (0.10 if args.backend == 'tfidf' else 0.25)
    index = Retriever(extract_chunks(Path(args.pdf).read_bytes()), args.backend)
    with open(args.questions, encoding='utf-8-sig', newline='') as f:
        questions = list(csv.DictReader(f))
    if not questions:
        p.error('Add labelled handbook questions to the CSV first.')
    rows = []
    for k in (3, 5, 10):
        for item in questions:
            q = item['question'].strip()
            expected = {int(x) for x in item['relevant_pages'].split(';') if x.strip()}
            if not q or not expected:
                p.error('Each question needs manually verified relevant PDF page numbers.')
            start = time.perf_counter()
            hits = index.search(q, k)
            elapsed = (time.perf_counter()-start)*1000
            precision, recall = page_metrics(hits, expected)
            row = dict(backend=args.backend,k=k,question=q,expected_pages=';'.join(map(str,sorted(expected))),retrieved_pages=';'.join(map(str,[h.chunk.page for h in hits])),page_precision=round(precision,4),page_recall=round(recall,4),retrieval_ms=round(elapsed,2),reference_answer=item.get('reference_answer',''),answer='',cited_pages='',citation_page_precision='',generation_ms='')
            if args.generate:
                filtered = eligible_hits(hits, threshold)
                start = time.perf_counter()
                answer = generate(q, filtered, args.model)
                row['generation_ms'] = round((time.perf_counter()-start)*1000,2)
                cited = set(CITATION.findall(answer))
                pages = {h.chunk.page for h in filtered if h.chunk.id in cited}
                row.update(answer=answer,cited_pages=';'.join(map(str,sorted(pages))),citation_page_precision=round(len(pages & expected)/len(pages),4) if pages else '')
            rows.append(row)
        group = [r for r in rows if r['k']==k]
        print(f'K={k}: page precision={mean(r["page_precision"] for r in group):.3f}, recall={mean(r["page_recall"] for r in group):.3f}, retrieval ms={mean(r["retrieval_ms"] for r in group):.2f}')
    out = Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'Saved {out}')

if __name__ == '__main__':
    main()
