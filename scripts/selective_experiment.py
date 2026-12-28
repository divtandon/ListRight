"""Step 0-3 of the "not sure" plan on the 6,363-product ABO catalog.

Split by photo (seed 42): 60% train (labelled examples for the adapters),
20% calibration (temperature, adapter settings, thresholds, conformal cut-off),
20% test (every number reported). Tasks: category (10 values) and color
(eBay's 16, judged inside the true category like listright/eval.py).

Methods, each giving per-value logits:
  zero-shot  SigLIP image vs text prompts (what ListRight does today)
  +vote      Tip-Adapter: zero-shot + a vote of labelled training photos,
             weighted by similarity exp(-beta * (1 - cos))
  +probe     zero-shot + a learned linear correction, kept small by an L2
             penalty so it starts from zero-shot (CLAP-style)
Confidence: "margin" (top-1 minus top-2 cosine; today's rule) or "prob"
(top softmax probability after temperature scaling).

Usage: python scripts/selective_experiment.py data/abo [photo|family]
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright import allowed_values  # noqa: E402
from listright.embed import embed_texts  # noqa: E402
from listright.pick_details import CATEGORY_WORDS, prompts  # noqa: E402
from listright.selective import (aurc, conformal_quantile, coverage_at_risk, fit_temperature,  # noqa: E402
                                 prediction_sets, softmax, threshold_for_risk)

SEED, TARGET_RISK, ALPHA = 42, 0.10, 0.10
LIKELY_RISK = 0.25  # "likely": pre-filled with a Check stamp when at most 1 in 4 such answers is wrong
PICKERS = Path(__file__).resolve().parents[1] / "models" / "pickers.npz"
CATS = list(CATEGORY_WORDS)


def load(root: Path):
    rows = list(csv.DictReader(open(root / "catalog.csv", encoding="utf-8")))
    vecs = np.load(root / "catalog_vectors.npy")
    cmap = {r["abo_color"]: r["proposed_ebay_color"]
            for r in csv.DictReader(open(root / "color_map_draft.csv", encoding="utf-8"))}
    return rows, vecs, cmap


def family(r):
    """Brand + first 3 name words after the brand: groups size/color variants of one
    product. ABO names start with "Amazon Brand - Rivet ...", so those words are skipped."""
    skip = {"amazon", "brand", "basics", "renewed"} | set(re.findall(r"[a-z]+", r["brand"].lower()))
    words = [w for w in re.findall(r"[a-z]+", r["item_name"].lower()) if w not in skip][:3]
    return (r["brand"].lower(), *words)


def split_groups(rows, by="photo", seed=SEED):
    """0/1/2 = train/calib/test. Rows sharing a photo (or a product family with
    by="family") land in the same split, so test items have no twin in training."""
    key = (lambda r: r["image_id"]) if by == "photo" else family
    parent = {}  # union-find over photos and keys, so a photo shared by two families joins them

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in rows:
        parent[find(("photo", r["image_id"]))] = find(("key", key(r)))
    photo_group = {r["image_id"]: find(("photo", r["image_id"])) for r in rows}
    size = {}
    for r in rows:
        size[photo_group[r["image_id"]]] = size.get(photo_group[r["image_id"]], 0) + 1
    names = sorted(size, key=str)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    which, seen = {}, 0  # fill train to 60% of products, then calib to 80%, rest test
    for g in names:
        which[g] = 0 if seen < 0.6 * len(rows) else 1 if seen < 0.8 * len(rows) else 2
        seen += size[g]
    return np.array([which[photo_group[r["image_id"]]] for r in rows])


def vote(f, train_f, train_y, k_classes, beta):
    """Tip-Adapter cache: similarity-weighted count of each value among training photos."""
    affinity = np.exp(-beta * (1.0 - f @ train_f.T))
    return affinity @ np.eye(k_classes)[train_y]


def train_probe(f, zs, y, lam, steps=300):
    """Learn W (d x k) so zs + f @ W fits y; lam * |W|^2 keeps it near zero-shot."""
    torch.manual_seed(SEED)
    f_t, zs_t, y_t = map(torch.as_tensor, (f, zs, y))
    w = torch.zeros(f.shape[1], zs.shape[1], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(zs_t + f_t @ w, y_t) + lam * (w ** 2).sum()
        loss.backward()
        opt.step()
    return w.detach().numpy()


def margin_conf(cos):
    top2 = np.sort(cos, axis=1)[:, -2:]
    return top2[:, 1] - top2[:, 0]


def report(name, logits_cal, logits_test, y_cal, y_test, cos_test=None):
    """All step 0-3 numbers for one method; temperature fitted on calibration only."""
    t = fit_temperature(logits_cal, y_cal)
    p_cal, p_test = softmax(logits_cal, t), softmax(logits_test, t)
    right_cal = p_cal.argmax(1) == y_cal
    right = p_test.argmax(1) == y_test
    conf_cal, conf = p_cal.max(1), p_test.max(1)
    thr = threshold_for_risk(conf_cal, right_cal, TARGET_RISK)
    thr_likely = min(thr, threshold_for_risk(conf_cal, right_cal, LIKELY_RISK))
    ans = conf >= thr
    likely = (conf >= thr_likely) & ~ans
    q = conformal_quantile(p_cal[np.arange(len(y_cal)), y_cal], ALPHA)
    sets = prediction_sets(p_test, q)
    out = {
        "method": name,
        "accuracy_all": float(right.mean()),
        "aurc_prob": aurc(conf, right),
        "aurc_margin": aurc(margin_conf(cos_test), right) if cos_test is not None else None,
        "coverage_at_90_oracle": coverage_at_risk(conf, right, TARGET_RISK),
        "step2_coverage": float(ans.mean()),
        "step2_accuracy": float(right[ans].mean()) if ans.any() else None,
        "likely_coverage": float(likely.mean()),
        "likely_accuracy": float(right[likely].mean()) if likely.any() else None,
        "step3_set_hit": float(np.mean([y_test[i] in s for i, s in enumerate(sets)])),
        "step3_mean_size": float(np.mean([len(s) for s in sets])),
        "step3_single": float(np.mean([len(s) == 1 for s in sets])),
        "step3_single_right": float(np.mean([s[0] == y_test[i] for i, s in enumerate(sets) if len(s) == 1])),
        "step3_max3": float(np.mean([len(s) <= 3 for s in sets])),
        "_fitted": {"temperature": t, "threshold": thr, "threshold_likely": thr_likely, "q": q},
    }
    return out


def run_task(task, f, y, k, zs_cos, split, tune_beta=(1, 3, 5.5, 8, 12), tune_lam=(0.0, 1e-5, 1e-4, 1e-3)):
    tr, ca, te = (split == 0), (split == 1), (split == 2)
    t0 = fit_temperature(zs_cos[ca], y[ca])
    zs = zs_cos * t0  # zero-shot logits on the calibration temperature
    results = [report("zero-shot", zs[ca], zs[te], y[ca], y[te], zs_cos[te])]

    # +vote: pick (alpha, beta) by calibration log-loss.
    best = None
    for beta in tune_beta:
        v_ca, v_te = vote(f[ca], f[tr], y[tr], k, beta), vote(f[te], f[tr], y[tr], k, beta)
        scale = 1.0 / (v_ca.sum(1, keepdims=True).mean())  # put the vote on a comparable scale
        for a in (1, 3, 10, 30):
            lc = zs[ca] + a * scale * v_ca
            p = softmax(lc, fit_temperature(lc, y[ca]))[np.arange(ca.sum()), y[ca]]
            nll = -np.log(np.clip(p, 1e-12, None)).mean()
            if best is None or nll < best[0]:
                best = (nll, beta, a, lc, zs[te] + a * scale * v_te)
    _, beta, a, lc, lt = best
    results.append(report(f"+vote (beta={beta}, alpha={a})", lc, lt, y[ca], y[te], zs_cos[te]))

    # +probe: pick lambda by calibration log-loss.
    best = None
    for lam in tune_lam:
        w = train_probe(f[tr], zs[tr], y[tr], lam)
        lc = zs[ca] + f[ca] @ w
        p = softmax(lc, fit_temperature(lc, y[ca]))[np.arange(ca.sum()), y[ca]]
        nll = -np.log(np.clip(p, 1e-12, None)).mean()
        if best is None or nll < best[0]:
            best = (nll, lam, lc, zs[te] + f[te] @ w, w)
    _, lam, lc, lt, w = best
    results.append(report(f"+probe (lambda={lam})", lc, lt, y[ca], y[te], zs_cos[te]))
    probe = {"w": w, "zs_temperature": t0, **results[-1]["_fitted"]}

    # +probe+vote: the vote added on top of the probe, same (alpha, beta) as above.
    v_ca, v_te = vote(f[ca], f[tr], y[tr], k, beta), vote(f[te], f[tr], y[tr], k, beta)
    scale = 1.0 / (v_ca.sum(1, keepdims=True).mean())
    results.append(report("+probe+vote", lc + a * scale * v_ca, lt + a * scale * v_te, y[ca], y[te], zs_cos[te]))
    for r in results:
        r.pop("_fitted")
    return {"task": task, "n": {"train": int(tr.sum()), "calib": int(ca.sum()), "test": int(te.sum())},
            "results": results, "probe": probe}


def type_labels(rows):
    """Weak Type labels from product names: the one eBay Type value the name contains
    ("... Office Chair, Black" -> Office Chair). Names with none or two are skipped, and so
    are categories with a single Type (nothing to decide). Leans easy: name words are clear."""
    y = []
    for r in rows:
        vals = allowed_values.values(r["product_type"], "Type")
        hit = [v for v in vals if v.lower() in r["item_name"].lower()] if len(vals) > 1 else []
        y.append(vals.index(hit[0]) if len(hit) == 1 else -1)
    return np.array(y)


def type_task(rows, vecs, split):
    """Type keeps the zero-shot margin rule (top-1 minus top-2 cosine); this calibrates its
    two cut-offs (sure: <= 10% wrong, likely: <= 25% wrong) and measures them on test."""
    y = type_labels(rows)
    right, margin = np.zeros(len(rows), bool), np.zeros(len(rows))
    for c in CATS:
        vals = allowed_values.values(c, "Type")
        idx = np.nonzero((y >= 0) & np.array([r["product_type"] == c for r in rows]))[0]
        if not len(idx):
            continue
        cos = vecs[idx] @ embed_texts(prompts("Type", vals, CATEGORY_WORDS[c])).T
        right[idx] = cos.argmax(1) == y[idx]
        margin[idx] = margin_conf(cos)
    ca, te = (y >= 0) & (split == 1), (y >= 0) & (split == 2)
    sure = threshold_for_risk(margin[ca], right[ca], TARGET_RISK)
    likely = min(sure, threshold_for_risk(margin[ca], right[ca], LIKELY_RISK))
    a, l = margin[te] >= sure, (margin[te] >= likely) & (margin[te] < sure)
    out = {"n_labelled": int((y >= 0).sum()), "test": int(te.sum()), "accuracy_all": float(right[te].mean()),
           "margin_sure": sure, "margin_likely": likely,
           "sure_coverage": float(a.mean()), "sure_accuracy": float(right[te][a].mean()) if a.any() else None,
           "likely_coverage": float(l.mean()), "likely_accuracy": float(right[te][l].mean()) if l.any() else None,
           "old_rule_coverage": float((margin[te] >= 0.01).mean()),
           "old_rule_accuracy": float(right[te][margin[te] >= 0.01].mean())}
    print("\n== type (zero-shot margin, labels from names)")
    for k, v in out.items():
        print(f"  {k:18} {v:.3f}" if isinstance(v, float) else f"  {k:18} {v}")
    return out


def main(root: Path, by: str = "photo"):
    rows, vecs, cmap = load(root)
    split = split_groups(rows, by)
    print(f"split by {by}")

    # Category: every product has one.
    y_cat = np.array([CATS.index(r["product_type"]) for r in rows])
    cat_text = embed_texts([f"a photo of a {CATEGORY_WORDS[c]}" for c in CATS])
    out = [run_task("category", vecs, y_cat, len(CATS), vecs @ cat_text.T, split)]

    # Color: only products whose ABO color maps cleanly to one eBay color.
    colors = allowed_values.values("CHAIR", "Color")
    keep = np.array([cmap.get(r["color"]) in colors for r in rows])
    y_col = np.array([colors.index(cmap[r["color"]]) if k else -1 for r, k in zip(rows, keep)])
    col_text = {c: embed_texts(prompts("Color", colors, CATEGORY_WORDS[c])) for c in CATS}
    col_cos = np.stack([vecs[i] @ col_text[r["product_type"]].T for i, r in enumerate(rows)])
    out.append(run_task("color", vecs[keep], y_col[keep], len(colors), col_cos[keep], split[keep]))

    for t in out:
        print(f"\n== {t['task']}  (train {t['n']['train']}, calib {t['n']['calib']}, test {t['n']['test']})")
        print(f"{'method':32} {'acc all':>7} {'AURC':>6} {'AURC margin':>11} {'cov@90%':>7} | "
              f"{'step2 cov':>9} {'acc':>5} | {'likely':>6} {'acc':>5} | {'set hit':>7} {'size':>4} {'single':>6} {'single ok':>9} {'<=3':>5}")
        for r in t["results"]:
            am = f"{r['aurc_margin']:.3f}" if r["aurc_margin"] is not None else "-"
            s2 = f"{r['step2_accuracy']:.1%}" if r["step2_accuracy"] is not None else "-"
            print(f"{r['method']:32} {r['accuracy_all']:7.1%} {r['aurc_prob']:6.3f} {am:>11} "
                  f"{r['coverage_at_90_oracle']:7.1%} | {r['step2_coverage']:9.1%} {s2:>5} | "
                  f"{r['likely_coverage']:6.1%} {(r['likely_accuracy'] or 0):5.1%} | "
                  f"{r['step3_set_hit']:7.1%} {r['step3_mean_size']:4.2f} {r['step3_single']:6.1%} "
                  f"{r['step3_single_right']:9.1%} {r['step3_max3']:5.1%}")
    types = type_task(rows, vecs, split)
    # Type, trained like color: one correction per category with enough name labels in 2+ types
    y_type = type_labels(rows)
    for c in CATS:
        vals = allowed_values.values(c, "Type")
        idx = np.nonzero((y_type >= 0) & np.array([r["product_type"] == c for r in rows]))[0]
        if len(idx) < 100 or len(set(y_type[idx][split[idx] == 0])) < 2:
            continue  # stools (all "Stool"), rugs (one Type), jars (22 labels): margin rule
        cos = vecs[idx] @ embed_texts(prompts("Type", vals, CATEGORY_WORDS[c])).T
        t = run_task(f"type_{c}", vecs[idx], y_type[idx], len(vals), cos, split[idx])
        t["values"] = vals
        out.append(t)
    probes = [t.pop("probe") for t in out]
    (root / f"selective_results_{by}.json").write_text(json.dumps(out + [{"task": "type", **types}], indent=2))
    for t in out[2:]:
        r = t["results"][2]  # +probe, what ships
        print(f"{t['task']:22} test {t['n']['test']:4}  all {r['accuracy_all']:.1%}  sure {r['step2_coverage']:.1%} @ "
              f"{(r['step2_accuracy'] or 0):.1%}  likely {r['likely_coverage']:.1%} @ {(r['likely_accuracy'] or 0):.1%}  "
              f"zero-shot all {t['results'][0]['accuracy_all']:.1%}")
    if by == "family":  # the split we report is the one the app ships
        save_pickers(PICKERS, out, probes, colors, types)


def save_pickers(path: Path, out, probes, colors, types):
    """What pick_details needs at run time: per task the value names, the
    correction W, the zero-shot temperature, the final temperature, the
    answer threshold (step 2) and the conformal cut-off (step 3)."""
    arrays = {}
    for t, p in zip(out, probes):
        task = t["task"]
        arrays[f"{task}_values"] = np.array(t.get("values") or (CATS if task == "category" else colors))
        arrays[f"{task}_w"] = p["w"].astype(np.float32)
        for k in ("zs_temperature", "temperature", "threshold", "threshold_likely", "q"):
            arrays[f"{task}_{k}"] = np.float64(p[k])
    arrays["type_margin_sure"] = np.float64(types["margin_sure"])
    arrays["type_margin_likely"] = np.float64(types["margin_likely"])
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **arrays)
    print(f"saved {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "photo")
