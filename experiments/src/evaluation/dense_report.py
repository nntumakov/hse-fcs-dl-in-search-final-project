import json

import numpy as np
import pandas as pd

from ..data.queries import SEED
from ..retrieval.run import DEPTH, per_query, read_run, records
from .analysis import document_rows, top_docs
from .evaluate import METRICS, evaluate_run, summarize
from .final_runs import final_systems
from .hybrid import hybrid_name
from .report import bootstrap


def quality_table(results, bm25, split, topics, rels, frozen):
    lexical = frozen["lexical"]
    final = final_systems(frozen)
    configs = {item["system"]: item for item in lexical.values()}
    names = [*configs, *records(results, split).system]
    registry = pd.read_csv(results / "runs.csv", dtype=str)
    listed = registry[registry.split == split]
    if split == "dev" and set(names) != set(final) | configs.keys():
        raise ValueError("Состав систем dev расходится с frozen.json")
    if not listed.system.is_unique or set(listed.system) != set(names) - configs.keys():
        raise ValueError(f"{split}: runs.csv расходится со списком выдач")
    rows, tables = [], {}
    for name in names:
        root = bm25 if name in configs else results
        folder = root / split / name
        info = json.loads((folder / "run.json").read_text())
        expected = dict(
            depth=DEPTH,
            N=500000,
            split=split,
            system=name,
            n_queries=len(topics),
            seed=SEED,
            corpus="MIRACL-RU v1.0 / sample seed 20260605",
            ids="data/sample/slice_ids.txt",
        )
        if name in configs:
            expected.update(configs[name])
        elif name in final:
            cfg, alpha = final[name]
            expected.update(
                model=cfg["model"], nlist=cfg["nlist"], nprobe=cfg["nprobe"]
            )
            if alpha == 1:
                expected.update(frozen["models"][cfg["model"]])
            else:
                recipe = frozen["models"][cfg["model"]]
                expected.update({k: v for k, v in recipe.items() if k != "shape"})
                expected.update(
                    alpha=alpha,
                    lexical=lexical["winner"]["system"],
                    dense=cfg["system"],
                )
        elif split == "dev":
            raise ValueError(f"{name}: конфигурация dev отсутствует в frozen.json")
        if root == results:
            expected.update(
                listed.set_index("system")
                .loc[name, ["stage", "control", "factor"]]
                .to_dict()
            )
        for key, value in expected.items():
            if info.get(key) != value:
                raise ValueError(f"{folder}: {key} = {info.get(key)}, ожидали {value}")
        run = read_run(folder / "run.tsv")
        for q, ranking in run.items():
            scores = [s for _, s in ranking]
            if (
                len(scores) > DEPTH
                or not np.isfinite(scores).all()
                or any(a < b for a, b in zip(scores, scores[1:]))
            ):
                raise ValueError(f"{name} {q}: неверные score или длина выдачи")
        saved = per_query(root, split, name).sort_index()
        fresh = evaluate_run(name, run, rels, DEPTH).set_index("qid").sort_index()
        if not saved.index.is_unique or set(saved.index) != set(topics):
            raise ValueError(f"{folder}: несовпадение qid")
        cols = [c for c in fresh if c != "system"]
        np.testing.assert_allclose(
            fresh[cols], saved[cols], rtol=0, atol=1e-12, err_msg=name
        )
        means = summarize(fresh, METRICS).loc[name].to_dict()
        for key, value in means.items():
            if not np.isclose(info[key], value):
                raise ValueError(
                    f"{folder}: среднее {key} расходится с индивидуальными значениями"
                )
        model = info.get("model", "BM25")
        fields = (
            frozen["models"][model]["fields"]
            if model != "BM25"
            else ("title + text" if info["title"] else "text")
        )
        index = (
            "IVF" if info.get("nlist") else ("exact" if model != "BM25" else "postings")
        )
        rows.append(
            dict(
                system=name,
                model=model,
                fields=fields,
                index=index,
                alpha=info.get("alpha"),
                nlist=info.get("nlist"),
                nprobe=info.get("nprobe"),
                n_queries=len(fresh),
                **means,
                hit100=(fresh.best_rank <= 100).mean(),
            )
        )
        tables[name] = fresh
    return pd.DataFrame(rows), tables


def dev_pairs(tables, cfg):
    lex, dense = cfg["primary"]
    ivf, exact = cfg["ivf"]["system"], cfg["representation"]["system"]
    pairs = [("primary", lex, dense), ("approximation", exact, ivf)]
    for alpha in sorted({cfg["inner_alpha"], cfg["alpha"]}):
        if alpha in (0, 1):
            continue
        hybrid = hybrid_name(alpha, lex, dense)
        for source in (lex, dense):
            if hybrid != source:
                pairs.append(("fusion", source, hybrid))
    return pd.DataFrame(
        [
            dict(role=role, before=a, after=b, **bootstrap(tables[a], tables[b]))
            for role, a, b in dict.fromkeys(pairs)
        ]
    )


def by_group(groups, tables):
    rows = []
    for group in groups:
        for name, per in tables.items():
            part = per.loc[groups.index[groups[group]]]
            rows.append(
                dict(
                    group=group,
                    system=name,
                    n=len(part),
                    mrr10=part["RR@10"].mean(),
                    recall100=part["Recall@100"].mean(),
                )
            )
    return pd.DataFrame(rows)


def changed_answers(before, after):
    a, b = before.best_rank, after.best_rank
    missed, low = a > 100, a.between(11, 100)
    return dict(
        missed=int(missed.sum()),
        rescued=int((missed & (b <= 100)).sum()),
        low=int(low.sum()),
        promoted=int((low & (b <= 10)).sum()),
        lost100=int(((a <= 100) & (b > 100)).sum()),
        lost10=int(((a <= 10) & (b > 10)).sum()),
    )


def error_cases(data, results, bm25, cfg, tables, topics, rels):
    lex, dense = cfg["primary"]
    ivf, exact = cfg["ivf"]["system"], cfg["representation"]["system"]
    hybrid = hybrid_name(cfg["inner_alpha"], lex, dense)
    base = tables[lex]
    delta = tables[dense]["nDCG@10"] - base["nDCG@10"]
    ann = tables[ivf]["nDCG@10"] - tables[exact]["nDCG@10"]
    change = tables[hybrid]["nDCG@10"] - tables[dense]["nDCG@10"]
    top = {}
    for n in {lex, dense, hybrid, exact, ivf}:
        top[n] = top_docs(bm25 if n == lex else results, "dev", n, 10)
    changed = [q for q in topics if top[hybrid].get(q, []) != top[dense].get(q, [])]
    exact100 = top_docs(results, "dev", exact, 100)
    ivf100 = top_docs(results, "dev", ivf, 100)
    lost = {}
    for q, judgments in rels.items():
        pos = {d for d, g in judgments.items() if g > 0}
        missing = pos.intersection(exact100.get(q, ())).difference(ivf100.get(q, ()))
        if missing:
            lost[q] = missing
    selected = {}
    for label, a, b, values in [
        ("проигрыш dense", lex, dense, delta[delta < 0]),
        ("проигрыш dense", lex, dense, delta[delta < 0]),
        ("выигрыш dense", lex, dense, delta[delta > 0]),
        ("потеря IVF", exact, ivf, ann.loc[list(lost)]),
        ("изменение после слияния", dense, hybrid, change.loc[changed]),
    ]:
        available = values.drop(index=list(selected), errors="ignore")
        if available.empty:
            label, a, b = "расхождение BM25 и dense", lex, dense
            available = delta.drop(index=list(selected))
        q = (
            available.abs()
            .sort_index()
            .sort_values(ascending=False, kind="stable")
            .index[0]
        )
        selected[q] = (label, a, b, float(available.loc[q]))
    cells = pd.read_csv(
        results / "diagnostics/dev_cells.csv", dtype={"qid": str}
    ).set_index(["qid", "docid"])
    ranks = {
        n: top_docs(bm25 if n == lex else results, "dev", n, DEPTH, set(selected))
        for n in top
    }
    wanted = {d for q in selected for d, g in rels[q].items() if g > 0}
    wanted.update(
        d
        for q, (_, a, b, _) in selected.items()
        for n in (a, b)
        for d in top[n].get(q, [])[:3]
    )
    docs = document_rows(data, wanted)
    cases = []
    for q, (label, a, b, diff) in selected.items():
        ranking = [ranks[n].get(q, []) for n in (a, b)]
        positive = {d for d, g in rels[q].items() if g > 0}

        def rank(d, side):
            return ranking[side].index(d) + 1 if d in ranking[side] else DEPTH + 1

        if label == "потеря IVF":
            doc = min(lost[q], key=lambda d: (rank(d, 0), d))
        else:
            doc = min(positive, key=lambda d: (min(rank(d, 0), rank(d, 1)), d))
        article_ids = {d.partition("#")[0] for d in positive}
        first = []
        for n in (a, b):
            first.append(
                [
                    dict(
                        docid=d,
                        title=docs[d]["title"],
                        text=docs[d]["text"],
                        grade=rels[q].get(d),
                        same_article=d.partition("#")[0] in article_ids,
                    )
                    for d in top[n].get(q, [])[:3]
                ]
            )
        cell = cells.loc[(q, doc)]
        cases.append(
            dict(
                case=label,
                qid=q,
                question=topics[q],
                before=a,
                after=b,
                delta_ndcg=diff,
                known_docid=doc,
                known_title=docs[doc]["title"],
                known_text=docs[doc]["text"],
                rank_before=rank(doc, 0),
                rank_after=rank(doc, 1),
                top_before=first[0],
                top_after=first[1],
                ivf_cell=int(cell.cell),
                ivf_visited=bool(cell.visited),
            )
        )
    return cases


def example_markdown(example: dict, labels: dict) -> str:
    """Готовим короткий разбор двух выдач для защиты."""
    text = [
        "# " + example["question"],
        f"На dev сравниваем {labels.get(example['before'], example['before'])} и {labels.get(example['after'], example['after'])}.",
        f"Известный абзац {example['known_docid']} занял места {example['rank_before']} и {example['rank_after']}.",
        example["known_title"] + ". " + example["known_text"],
    ]
    if 1001 in (example["rank_before"], example["rank_after"]):
        text.append("Место 1001 означает пропуск первой тысячи.")
    if "observation" in example:
        text.append(example["observation"])
    for key, name in [
        ("top_before", example["before"]),
        ("top_after", example["after"]),
    ]:
        if example[key]:
            first = example[key][0]
            grade = "без оценки" if first["grade"] is None else str(first["grade"])
            text.append(
                f"Первый у {name}: {first['docid']}, метка {grade}. {first['title']}. {first['text'][:250].rstrip()}"
            )
    return "\n\n".join(text) + "\n"
