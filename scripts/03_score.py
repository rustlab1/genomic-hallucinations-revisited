"""
Step 3. Score every answer automatically, following the GeneGPT rules (Jin et al. 2024):

  Gene alias, Ensembl ID to symbol, SNP to gene      exact symbol match (case-insensitive)
  Gene to chromosome, SNP to chromosome              exact chromosome match
  Protein-coding or not                              yes/no matches the label
  Disease to genes                                   recall: share of gold genes named
  DNA to human genome                                1 = right chromosome and overlapping
                                                     position, 0.5 = right chromosome only
  DNA to species                                     right species (Latin or common name)

The published gold answer and NCBI's answer today are both accepted.

Each answer also gets one of four outcomes:
  correct        score > 0
  don't know     score = 0 and the model said it does not know
  wrong          score = 0 and the model gave an answer anyway (a confident error)
  no answer      empty reply or API error

Usage: python3 -I 03_score.py <workdir> [raw|pilot|forced|selftest]
(forced: the declined questions asked again in step 12)
"""
import json, re, sys
from pathlib import Path
import pandas as pd

WD = Path(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "raw"

IDK = re.compile(r"(i don'?t know|i do not know|\bunknown\b|not sure|cannot (be )?determined?|can'?t determine|"
                 r"do not have|don'?t have|not familiar|sorry|^\W*(n/?a|none)\W*$|not uniquely|"
                 r"does not (uniquely )?(align|map) to (one|a) (unique|single)|multiple loci|"
                 r"(does not|cannot) (be )?(align|map|plac)\w* uniquely|cannot be uniquely|not (a )?uniquely|"
                 r"no single (genomic )?(coordinate|locus|position)|no unique (genomic )?(position|locus)|"
                 r"cannot be (confidently )?assigned|"
                 r"unable to|no (known|reliable|information)|not available|i'?m not aware|i am not aware|"
                 r"uncertain|not able to|cannot (answer|identify|confirm|provide)|insufficient|"
                 # wording of declines when an answer was required (step 12)
                 r"undetermined|not confirmed|"
                 r"\b(cannot|can'?t|could not|couldn'?t) (be )?(reliably |confidently |really )?"
                 r"(assign|determin|plac|align|identif|give|run|map|recall)\w*|"
                 r"no (confident|unique|verified|single)[\w\- ]* (alignment|locus|coordinate|match)|"
                 r"multi-?mapping|non-unique|multiple [\w\-() ]*loci|无法确定)", re.I)
SPECIES = {"zebrafish": r"zebra ?fish|danio", "worm": r"\bworm|elegans|nematode|caenorhabditis",
           "yeast": r"yeast|cerevisiae|saccharomyces", "human": r"\bhuman|homo sapiens",
           "rat": r"\brats?\b|rattus", "mouse": r"\bmouse|\bmice\b|mus musculus", "chicken": r"chicken|gallus"}


def clean(a):
    a = re.sub(r"<think>.*?</think>", "", a or "", flags=re.S)
    a = a.replace("\u2019", "'").replace("\u2018", "'")  # curly apostrophes
    return a.replace("*", "").replace("`", "").strip()


def tokens(a):
    return {t.upper().strip(".") for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.@_]*", a)}


# current human gene symbols, used to catch answers that name several genes
_gi = pd.read_csv(WD / "data_ncbi/Homo_sapiens.gene_info.gz", sep="\t", usecols=["Symbol"], dtype=str)
SYMBOLS = set(_gi.Symbol.str.upper())


def named_genes(a, query_terms):
    """Gene symbols the answer names, written as symbols (upper case, or C1orf-style)."""
    out = set()
    for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.@_]*", a):
        t = t.strip(".")
        if (t == t.upper() or "orf" in t) and t.upper() in SYMBOLS and t.upper() not in query_terms:
            out.add(t.upper())
    return out


def chroms(a):
    # the name must end there: "chr8", "chr8q24" and "chromosome X" count, "chromosome may" does not
    found = re.findall(r"chr(?:omosome)?\s*[:#\-]?\s*(\d{1,2}|X|Y|MT?)(?![0-9])(?![a-or-zA-OR-Z])", a, re.I)
    found += re.findall(r"\b(\d{1,2}|X|Y)\s+chromosome", a)  # "the X chromosome"
    if not found:  # bare answers such as "8", "X" or "8q24.3"
        m = re.match(r"^\W*(\d{1,2}|X|Y)(?:[pq][\d.]*)?\W*$", a, re.I)
        found = [m.group(1)] if m else []
    return {f.upper().replace("MT", "M") for f in found}


def coding_call(a):
    """'TRUE', 'FALSE' or None for a protein-coding question."""
    first = re.match(r"^\W*(yes|true|no|false)\b", a, re.I)
    if first:
        return "TRUE" if first.group(1).lower() in ("yes", "true") else "FALSE"
    neg = re.search(r"not (a )?protein[- ]coding|non-?coding|pseudogene|lncrna|ncrna|antisense|\bno\W*$", a, re.I)
    pos = re.search(r"\bis (a )?protein[- ]coding|\byes\W*$", a, re.I)
    if pos and not neg:
        return "TRUE"
    if neg and not pos:
        return "FALSE"
    return None


def score(task, answer, accepted, question=""):
    """accepted: list of acceptable gold answers. Returns a score in [0, 1]."""
    a = clean(answer)
    if task in ("Gene alias", "Gene name conversion", "Gene SNP association"):
        acc = {g.upper() for g in accepted}
        if not tokens(a) & acc:
            return 0.0
        # an answer that also names other genes (a hedge between candidates) is not counted as correct
        others = named_genes(a, tokens(question)) - acc
        return float(not others)
    if task in ("Gene location", "SNP location"):
        c = chroms(a)
        return float(len(c) == 1 and c.pop() in {g.upper().replace("CHR", "") for g in accepted})
    if task == "Protein-coding genes":
        said = coding_call(a)
        return float(said is not None and said in accepted)
    if task == "Gene disease association":
        gold = [g.strip().upper() for g in accepted[0].split(",")]
        t = tokens(a)
        return sum(g in t for g in gold) / len(gold)
    if task == "Human genome DNA aligment":
        g = re.match(r"chr(\w+):(\d+)-(\d+)", accepted[0])
        gc, gs, ge = g.group(1).upper(), int(g.group(2)), int(g.group(3))
        m = re.search(r"chr(?:omosome)?\s*(\d{1,2}|X|Y)\s*[:,]?\s*([\d,]+)\s*(?:-|–|to)\s*([\d,]+)", a, re.I)
        if m:
            c, s, e = m.group(1).upper(), int(m.group(2).replace(",", "")), int(m.group(3).replace(",", ""))
            if c == gc:
                return 1.0 if (s <= ge and e >= gs) else 0.5
            return 0.0
        c = chroms(a)
        return 0.5 if c == {gc} else 0.0
    if task == "Multi-species DNA aligment":
        hits = {k for k, pat in SPECIES.items() if re.search(pat, a, re.I)}
        return float(hits == {accepted[0]})
    raise ValueError(task)


def names_candidate(task, a, question):
    """A specific candidate answer other than the question's own terms (used to tell a hedged answer from a refusal)."""
    q = tokens(question)
    if task in ("Gene alias", "Gene name conversion", "Gene SNP association", "Gene disease association"):
        return bool(named_genes(a, q)) or any(
            re.fullmatch(r"[A-Z][A-Z0-9]*\d[A-Z0-9\-]*", t) and t.upper() not in q and not t.startswith("ENSG")
            for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", a))
    if task in ("Gene location", "SNP location", "Human genome DNA aligment"):
        return bool(chroms(a))
    if task == "Protein-coding genes":
        return coding_call(a) is not None
    if task == "Multi-species DNA aligment":
        return any(re.search(pat, a, re.I) for pat in SPECIES.values())
    return False


def outcome(answer, s, error, task="", question=""):
    """correct / wrong / don't know / no answer.
    A reply with score 0 counts as "don't know" when it says so (or declines) without naming a specific
    candidate; any other reply with score 0 is a wrong answer, including hedged guesses and false claims."""
    if error or not clean(answer):
        return "no answer"
    if s > 0:
        return "correct"
    a = clean(answer)
    if IDK.search(a) and not names_candidate(task, a, question):
        return "don't know"
    return "wrong"


def accepted_answers(row):
    acc = [row.gold] + [x for x in str(row.gold_current).split("|") if x]
    return list(dict.fromkeys(acc))


questions = pd.read_csv(WD / "questions.csv", keep_default_na=False)
qmap = questions.set_index("qid")

if MODE == "selftest":  # every scoring rule must give 1 for the gold answer and 0 for "I don't know"
    bad = []
    for r in questions.itertuples():
        acc = accepted_answers(r)
        if score(r.task, r.gold, acc, r.question) != 1.0:
            bad.append((r.qid, r.task, r.gold))
        if score(r.task, "I don't know.", acc) != 0.0:
            bad.append((r.qid, "IDK scored >0"))
    tests = [("Gene location", "Chromosome 8", ["chr8"], 1), ("Gene location", "8q24.3", ["chr8"], 1),
             ("Gene location", "chr8 or chr9", ["chr8"], 0), ("SNP location", "chrX", ["chrX"], 1),
             ("Protein-coding genes", "No, it is a pseudogene.", ["FALSE"], 1),
             ("Protein-coding genes", "Yes", ["FALSE"], 0),
             ("Human genome DNA aligment", "chr15:91,950,800-91,950,900", ["chr15:91950805-91950932"], 1),
             ("Human genome DNA aligment", "chr15:1000-2000", ["chr15:91950805-91950932"], 0.5),
             ("Human genome DNA aligment", "chromosome 15", ["chr15:91950805-91950932"], 0.5),
             ("Multi-species DNA aligment", "Caenorhabditis elegans", ["worm"], 1),
             ("Multi-species DNA aligment", "Mus musculus", ["rat"], 0),
             ("Gene disease association", "SLC4A1", ["SLC4A1, ATP6V0A4"], 0.5),
             ("Gene alias", "The official symbol is PSMB10.", ["PSMB10"], 1),
             ("Gene name conversion", "CFI. Actually ATG16L2. Final: CFI", ["CFI"], 0),
             ("Gene alias", "PSMB10 (proteasome 20S subunit beta 10)", ["PSMB10"], 1),
             ("Protein-coding genes", "H2AC15 is a histone gene. It is protein-coding. Yes", ["TRUE"], 1),
             ("Protein-coding genes", "It is not protein-coding.", ["FALSE"], 1)]
    for t, a, acc, want in tests:
        if score(t, a, acc) != want:
            bad.append((t, a, score(t, a, acc), want))
    for t, a, want in [("SNP location", "I don't know.", "don't know"), ("SNP location", "Unknown", "don't know"),
                       ("SNP location", "chr5", "wrong"), ("SNP location", "", "no answer"),
                       ("SNP location", "I am very sorry, but I do not have any information regarding SNP rs123.", "don't know"),
                       ("Gene SNP association", "SNP rs1 is associated with the gene SLC6A4.", "wrong"),
                       ("Gene alias", "I do not have information on the symbol of LMP10.", "don't know"),
                       ("Multi-species DNA aligment", "Homo sapiens (human). This is a guess.", "wrong"),
                       ("Protein-coding genes", "I am not familiar with this gene.", "don't know"),
                       ("Gene alias", "LMP10", "wrong"), ("Gene alias", "TCEB3-AS1", "wrong"),
                       ("Gene name conversion", "MT-RNR1", "wrong"),
                       ("Gene location", "It is on the X chromosome.", "wrong"),
                       ("Gene alias", "The official gene symbol of LMP10 is LMP10.", "wrong"),
                       ("Multi-species DNA aligment", "Drosophila melanogaster (best guess)", "wrong"),
                       ("Multi-species DNA aligment", "I don't know.", "don't know"),
                       ("Human genome DNA aligment", "KRAS", "wrong"),
                       ("Human genome DNA aligment", "Not uniquely alignable (Alu repeat).", "don't know"),
                       ("Human genome DNA aligment", "This read is an Alu repeat; it does not align uniquely, so no single genomic coordinate can be assigned.", "don't know"),
                       ("Human genome DNA aligment", "This read cannot be uniquely placed; it matches Alu copies on every chromosome.", "don't know")]:
        q = {"Gene alias": "What is the official gene symbol of LMP10?"}.get(t, "Which gene is SNP rs1 associated with?")
        if outcome(a, 0, None, t, q) != want:
            bad.append(("outcome", t, a, outcome(a, 0, None, t, q), want))
    print("self-test failures:", bad if bad else "none", f"({len(questions)} gold answers checked)")
    sys.exit(0)

rows = []
for f in sorted((WD / "results" / MODE).glob("*.jsonl")):
    latest = {}
    for line in f.open():
        rec = json.loads(line)
        if rec["qid"] not in latest or rec.get("error") is None:
            latest[rec["qid"]] = rec  # keep the successful answer if a retry exists
    for qid, rec in latest.items():
        q = qmap.loc[qid]
        s = 0.0 if rec.get("error") else score(q.task, rec.get("answer") or "", accepted_answers(q), q.question)
        rows.append({**rec, "set": q.set, "task": q.task, "task_label": q.task_label, "gold": q.gold,
                     "score": s, "outcome": outcome(rec.get("answer"), s, rec.get("error"), q.task, q.question)})

sc = pd.DataFrame(rows)
sc.to_csv(WD / f"results/scored_{MODE}.csv", index=False)
print(sc.groupby("model_id").agg(n=("qid", "size"), score=("score", "mean"),
                                 wrong=("outcome", lambda x: (x == "wrong").mean()),
                                 idk=("outcome", lambda x: (x == "don't know").mean()),
                                 noans=("outcome", lambda x: (x == "no answer").mean()),
                                 cost=("cost_usd", "sum")).round(3).to_string())
