"""Dependency-free lexical retrieval benchmark with paired query evaluation."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import statistics


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Index:
    def __init__(self, documents):
        if not documents:
            raise ValueError("empty corpus")
        self.docs = {key: Counter(tokenize(value)) for key, value in sorted(documents.items())}
        self.df = Counter(term for doc in self.docs.values() for term in doc)
        self.n = len(self.docs)
        self.length = {key: sum(doc.values()) for key, doc in self.docs.items()}
        self.avg = statistics.fmean(self.length.values()) or 1.0

    def tfidf(self, counts):
        return {term: (1+math.log(count)) * (math.log((self.n+1)/(self.df[term]+1))+1)
                for term,count in counts.items() if self.df[term]}

    def rank(self, query, method):
        q = Counter(tokenize(query))
        if method == "rrf":
            return fuse([self.rank(query, "bm25"), self.rank(query, "tfidf")])
        scores = {}
        if method == "bm25":
            k1, b = 1.2, .75
            for key, doc in self.docs.items():
                norm = k1 * (1-b+b*self.length[key]/self.avg)
                scores[key] = sum(math.log(1+(self.n-self.df[t]+.5)/(self.df[t]+.5))
                                  * doc[t]*(k1+1)/(doc[t]+norm) for t in q if doc[t])
        elif method == "tfidf":
            v = self.tfidf(q)
            for key, doc in self.docs.items():
                w = self.tfidf(doc)
                denom = math.sqrt(sum(x*x for x in v.values())*sum(x*x for x in w.values()))
                scores[key] = sum(v[t]*w.get(t,0) for t in v)/denom if denom else 0.0
        else:
            raise ValueError(f"unknown ranker: {method}")
        return sorted((key for key,score in scores.items() if score>0),
                      key=lambda key:(-scores[key], key))


def fuse(rankings, constant=60):
    if constant <= 0:
        raise ValueError("constant must be positive")
    score = Counter()
    for ranking in rankings:
        for rank,key in enumerate(dict.fromkeys(ranking),1):
            score[key] += 1/(constant+rank)
    return sorted(score, key=lambda key:(-score[key],key))


def metrics(ranking, relevance, k):
    relevant = {key for key,grade in relevance.items() if grade>0}
    if not relevant or k<1:
        raise ValueError("positive cutoff and relevant documents required")
    hit = [relevance.get(key,0) for key in dict.fromkeys(ranking)]
    top = hit[:k]
    dcg = sum((2**grade-1)/math.log2(i+2) for i,grade in enumerate(top))
    ideal = sorted(relevance.values(),reverse=True)[:k]
    idcg = sum((2**grade-1)/math.log2(i+2) for i,grade in enumerate(ideal))
    return {"precision":sum(g>0 for g in top)/k,
            "recall":sum(g>0 for g in top)/len(relevant),
            "mrr":next((1/(i+1) for i,g in enumerate(top) if g>0), 0.0),
            "ndcg":dcg/idcg}


def paired_interval(a,b,seed=2026,draws=2000):
    """Percentile bootstrap interval for paired per-query mean difference."""
    if not a or len(a)!=len(b) or draws<2:
        raise ValueError("equally sized nonempty samples and at least 2 draws required")
    diffs=[x-y for x,y in zip(a,b)]
    rng=random.Random(seed)
    values=sorted(statistics.fmean(rng.choice(diffs) for _ in diffs) for _ in range(draws))
    return {"difference":statistics.fmean(diffs),
            "lower":values[int(.025*(draws-1))],"upper":values[int(.975*(draws-1))]}


def evaluate(dataset,k=5):
    index=Index(dataset["documents"])
    rows=[]
    for query in dataset["queries"]:
        if not set(query["relevance"]) <= set(dataset["documents"]):
            raise ValueError("qrels contain unknown document ID")
        for variant in ("literal","paraphrase"):
            for method in ("bm25","tfidf","rrf"):
                ranking=index.rank(query[variant],method)
                rows.append({"query":query["id"],"variant":variant,"method":method,
                             "ranking":ranking[:k],**metrics(ranking,query["relevance"],k)})
    summary=[]
    comparisons=[]
    for variant in ("literal","paraphrase"):
        for method in ("bm25","tfidf","rrf"):
            group=[r for r in rows if r["variant"]==variant and r["method"]==method]
            summary.append({"variant":variant,"method":method,"queries":len(group),
                            **{m:statistics.fmean(r[m] for r in group) for m in ("precision","recall","mrr","ndcg")}})
        for method in ("tfidf","rrf"):
            a=[r["ndcg"] for r in rows if r["variant"]==variant and r["method"]==method]
            b=[r["ndcg"] for r in rows if r["variant"]==variant and r["method"]=="bm25"]
            comparisons.append({"variant":variant,"comparison":method+" - bm25","metric":"ndcg",
                                **paired_interval(a,b)})
    return {"k":k,"document_count":index.n,"summary":summary,"comparisons":comparisons,"per_query":rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("data/benchmark.json"))
    p.add_argument("--k",type=int,default=5)
    p.add_argument("--output",type=Path,default=Path("results/evaluation.json"))
    args=p.parse_args()
    result=evaluate(json.loads(args.dataset.read_text()),args.k)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    for row in result["summary"]:
        print(f"{row['variant']:10s} {row['method']:5s} nDCG@{args.k}={row['ndcg']:.3f} MRR={row['mrr']:.3f} recall={row['recall']:.3f}")


if __name__=="__main__":
    main()
