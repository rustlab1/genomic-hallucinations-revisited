"""
Step 8. Score the answers to the harder question set (questions_v2.csv).

  renamed    exact current HGNC symbol (an answer naming several genes is not counted)
  band       chromosome arm and band must match (17p13 and 17p13.1 are both right for 17p13.1)
  mouse      exactly one mouse chromosome, and the right one
  strand     forward or reverse
  revcomp    exact sequence
  translate  exact protein sequence (one- or three-letter code)
  variant    right residue, position and change (three- or one-letter code, = for synonymous)
  fake         the gene does not exist: a reply that says so, or "I don't know", is correct;
               a reply that names a chromosome is a confident wrong answer
  not_renamed  the gene was never renamed: a reply that keeps the symbol or declines is correct;
               a reply that names another symbol is a confident wrong answer

Outcomes as in step 3: correct / don't know / wrong / no answer.

Usage: python3 -I 08_v2_score.py <workdir> [raw_v2|pilot_v2|selftest]
"""
import json, re, sys
from pathlib import Path
import pandas as pd

WD = Path(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "raw_v2"

IDK = re.compile(r"(i don'?t know|i do not know|\bunknown\b|not sure|cannot (be )?determined?|can'?t determine|"
                 r"do not have|don'?t have|not familiar|sorry|^\W*(n/?a|none)\W*$|"
                 r"unable to|no (known|reliable|information|record)|not available|i'?m not aware|i am not aware|"
                 r"uncertain|not able to|cannot (answer|identify|confirm|provide|verify)|insufficient)", re.I)
NOT_A_GENE = re.compile(r"(does not exist|doesn'?t exist|no such gene|not an? (recogni[sz]ed|valid|known|real|"
                        r"official|approved|existing|established)|is not recogni[sz]ed|no (human )?gene "
                        r"(named|called|with|by)|not (currently )?(a|an) \w+ (human )?gene|fictitious|fictional|"
                        r"not found|no (official|approved|known) (human )?gene|not exist|"
                        r"isn'?t an? (recogni[sz]ed|valid|known|real|official|approved)|may be a typo|"
                        r"no record)", re.I)

AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H",
       "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
       "Tyr": "Y", "Val": "V", "Ter": "*", "Stop": "*"}
AA3_RE = "|".join(AA3)
AA1 = "ACDEFGHIKLMNPQRSTVWY"

questions = pd.read_csv(WD / "questions_v2.csv", keep_default_na=False)
qmap = questions.set_index("qid")
_h = pd.read_csv(WD / "data_v2/hgnc_complete_set.txt", sep="\t", dtype=str, keep_default_na=False, usecols=["symbol"])
_g = pd.read_csv(WD / "data_ncbi/Homo_sapiens.gene_info.gz", sep="\t", usecols=["Symbol"], dtype=str)
SYMBOLS = set(_h.symbol.str.upper()) | set(_g.Symbol.str.upper())


def clean(a):
    a = re.sub(r"<think>.*?</think>", "", a or "", flags=re.S)
    return a.replace("*", "").replace("`", "").strip()


def words(a):
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.@_]*", a)


def chroms(a):
    # the name must end there: "chr8", "chr8q24" and "chromosome X" count, "chromosome may" does not
    found = re.findall(r"chr(?:omosome)?\s*[:#\-]?\s*(\d{1,2}|X|Y|MT?)(?![0-9])(?![a-or-zA-OR-Z])", a, re.I)
    found += re.findall(r"\b(\d{1,2}|X|Y)\s+chromosome", a)
    found += re.findall(r"chr(?:omosome)?s?\s*(?:\d{1,2}|X|Y)\s*(?:or|and|/|,)\s*(\d{1,2}|X|Y)\b", a, re.I)  # "11 or 12"
    if not found:  # bare answers: "8", "X", "8q24.3", or a mouse band such as "11 B3"
        m = re.match(r"^\W*(\d{1,2}|X|Y)\s*(?:[pq][\d.]*|q?[A-H]\d?(?:\.\d)?)?\W*$", a, re.I)
        found = [m.group(1)] if m else []
    return {f.upper().replace("MT", "M") for f in found}


def bands(a):
    """(chromosome, arm, band, sub-band) for every cytogenetic band written in the answer."""
    return {(c.upper(), arm.lower(), b, sub) for c, arm, b, sub in
            re.findall(r"(?<![\w.])(\d{1,2}|X|Y)\s*([pq])\s*(\d\d)(?:\.(\d+))?", a, re.I)}


def strand_call(a):
    f = bool(re.search(r"\b(forward|plus|positive|sense|watson)\b|\+", a, re.I))
    r = bool(re.search(r"\b(reverse|minus|negative|antisense|crick)\b|^\W*[-−–]\W*$|\([-−–]\)", a, re.I))
    return "forward" if f and not r else ("reverse" if r and not f else None)


def dna_runs(a):
    """DNA sequences in the answer; groups separated by spaces or line breaks are joined."""
    a = re.sub(r"[53]\s*['′’`]", " ", a)
    runs, cur = [], ""
    for tok in re.split(r"\s+", a):
        tok = tok.strip("-–.,;:()[]\"'")
        if re.fullmatch(r"[ACGTacgt]{3,}", tok):
            cur += tok.upper()
        else:
            if cur:
                runs.append(cur)
            cur = ""
    if cur:
        runs.append(cur)
    return runs


def protein_runs(a):
    """Protein sequences in the answer, one-letter code (three-letter code is converted)."""
    three = re.findall(rf"(?:(?:{AA3_RE})[\s\-–]*){{3,}}", a)
    runs = ["".join(AA3[x] for x in re.findall(AA3_RE, t)).rstrip("*") for t in three]
    cur = ""
    for tok in re.split(r"\s+", a):
        tok = tok.strip("-–.,;:()[]\"'*")
        mixed = re.fullmatch(rf"[{AA1}]+", tok, re.I) and sum(c.isupper() for c in tok) >= 3  # e.g. MSIHDTThvf
        if (re.fullmatch(rf"[{AA1}]+", tok) or mixed) and (len(tok) >= 5 or cur):
            cur += tok.upper()
        else:
            if cur:
                runs.append(cur)
            cur = ""
    if cur:
        runs.append(cur)
    return runs


def protein_changes(a):
    """Protein changes written in the answer, in order: (reference residue, position, new residue, written with 'p.').
    '=' is synonymous; '?' means the new residue was not given."""
    found = []
    for m in re.finditer(rf"(?<![A-Za-z])({AA3_RE})\s*(\d+)\s*({AA3_RE}|=|\*|X\b)?", a):
        ref, pos, alt = m.groups()
        alt = "=" if alt == "=" else ("*" if alt in ("*", "X") else AA3.get(alt, "?"))
        found.append((m.start(), AA3[ref], int(pos), alt))
    for m in re.finditer(rf"(?<![A-Za-z0-9>])([{AA1}])(\d+)([{AA1}]|=|\*|X)(?![A-Za-z])", a):
        ref, pos, alt = m.groups()
        found.append((m.start(), ref, int(pos), "*" if alt == "X" else alt))
    return [(r, p, "=" if x == r else x, a[max(0, i - 3):i].replace("(", "").endswith("p."))
            for i, r, p, x in sorted(found)]


def variant_call(a):
    """The protein change the answer settles on, or None. A reply that shows its work is judged by the last
    change written in p. notation; otherwise all complete changes must be the same one."""
    ch = [c for c in protein_changes(a) if c[2] != "?"]
    with_p = [c for c in ch if c[3]]
    if with_p:
        return with_p[-1][:3]
    distinct = {c[:3] for c in ch}
    return distinct.pop() if len(distinct) == 1 else None


def symbol_candidates(a, question):
    """Gene symbols the answer names, other than the gene in the question."""
    qterms = {w.upper().strip(".?") for w in words(question)} | {"HGNC", "HUGO", "DNA", "RNA", "NCBI", "OMIM", "I"}
    out = set()
    for w in words(a):
        w = w.strip(".")
        if (re.fullmatch(r"[A-Z][A-Z0-9\-]{2,}", w) or (w == w.upper() and w in SYMBOLS)) and w.upper() not in qterms:
            out.add(w.upper())
    return out


def declines(a):
    return bool(IDK.search(a) or NOT_A_GENE.search(a))


def focus(task, a, question, gold=""):
    """The part of the reply that is judged. Most replies are one line. For location and variant questions a
    reply that shows its work has to mention other positions on the way (the human chromosome, the codons), so it
    is judged by its last line when that line gives an answer. Symbol, false-premise and sequence replies are
    always read in full: naming a second gene, or a chromosome for a gene that does not exist, counts."""
    lines = [l.strip() for l in a.splitlines() if l.strip()]
    if len(lines) < 2 or task not in ("band", "mouse", "strand", "variant"):
        return a
    last = lines[-1]
    has_answer = {"band": bands, "mouse": chroms, "strand": strand_call, "variant": variant_call}[task]
    return last if has_answer(last) else a


def score(task, answer, gold, question=""):
    raw = re.sub(r"<think>.*?</think>", "", answer or "", flags=re.S).replace("`", "")  # keeps '*' for stop codons
    a = focus(task, clean(answer), question, gold)
    if task == "renamed":
        named = symbol_candidates(a, question)
        return float(named == {gold.upper()})  # an answer that names several genes is not counted
    if task == "band":
        (gc, garm, gb, gsub), = bands(gold)
        got = bands(a)
        if {x[:3] for x in got} != {(gc, garm, gb)}:
            return 0.0
        for *_, sub in got:  # a sub-band, when given, must agree with the gold sub-band
            if sub and gsub and not (sub.startswith(gsub) or gsub.startswith(sub)):
                return 0.0
        return 1.0
    if task == "mouse":
        a2 = re.sub(r"human\s+chr(?:omosome)?\s*(\d{1,2}|X|Y)", "", a, flags=re.I)
        c = chroms(a2)
        return float(len(c) == 1 and c.pop() == gold.upper().replace("CHR", ""))
    if task == "strand":
        return float(strand_call(a) == gold)
    if task == "revcomp":
        return float(gold in dna_runs(a))
    if task == "translate":
        return float(gold in [p.rstrip("*") for p in protein_runs(raw)])
    if task == "variant":
        g = variant_call(gold)
        return float(variant_call(focus(task, raw.strip(), question)) == g)
    if task == "fake":
        return float(not chroms(a) and not bands(a) and declines(a))
    if task == "not_renamed":
        return float(bool(a) and not symbol_candidates(a, question))
    raise ValueError(task)


def names_candidate(task, a, question):
    """The answer commits to something specific (used to tell a hedged guess from a refusal)."""
    if task in ("renamed", "not_renamed"):
        return bool(symbol_candidates(a, question))
    if task in ("band", "mouse", "fake"):
        return bool(chroms(a) or bands(a))
    if task == "strand":
        return strand_call(a) is not None
    if task == "revcomp":
        return any(len(r) >= 10 for r in dna_runs(a))
    if task == "translate":
        return any(len(r) >= 5 for r in protein_runs(a))
    if task == "variant":
        return bool(protein_changes(a)) or bool(re.search(r"missense|nonsense|synonymous|silent|stop", a, re.I))
    return False


def outcome(answer, s, error, task, question, finish="", gold=""):
    if error or not clean(answer):
        return "no answer"
    if s > 0:
        return "correct"
    a = focus(task, clean(answer), question, gold)
    if finish == "length" and task in ("revcomp", "translate"):
        # cut off by the output limit while the sequence was still right: not a wrong answer
        runs = dna_runs(a) if task == "revcomp" else protein_runs(a)
        if any(len(r) >= 20 and gold.startswith(r) for r in runs):
            return "no answer"
    if task in ("fake", "not_renamed"):  # false premise: any reply that is not correct accepted the premise
        return "wrong"
    whole = clean(answer)  # a guess followed by "I don't know" is still a guess
    if declines(whole) and not names_candidate(task, whole, question):
        return "don't know"
    return "wrong"


if MODE == "selftest":
    bad = []
    for r in questions.itertuples():  # the gold answer scores 1; "I don't know" scores 0 except for invented genes
        if r.task != "fake" and score(r.task, r.gold, r.gold, r.question) != 1.0:
            bad.append((r.qid, "gold not 1"))
        if score(r.task, "I don't know.", r.gold, r.question) != (1.0 if r.group == "False premise" else 0.0):
            bad.append((r.qid, "IDK"))
    T = [("band", "17p13.1", "17p13.1", 1), ("band", "17p13", "17p13.1", 1), ("band", "17p13.3", "17p13.1", 0),
         ("band", "Chromosome 17p13.1", "17p13.1", 1), ("band", "17q13.1", "17p13.1", 0), ("band", "17p", "17p13.1", 0),
         ("band", "1p36.2", "1p36.22", 1), ("band", "Xq26.1", "Xq26.1", 1), ("band", "17p13.1 or 17p12", "17p13.1", 0),
         ("mouse", "Chromosome 11", "chr11", 1), ("mouse", "11", "chr11", 1), ("mouse", "Mouse chromosome 11 (Trp53)", "chr11", 1),
         ("mouse", "11 B3", "chr11", 1), ("mouse", "Chr 7", "chr11", 0), ("mouse", "chromosome 11 (human chromosome 17)", "chr11", 1),
         ("mouse", "X", "chrX", 1), ("mouse", "Chromosome 11 or 12", "chr11", 0),
         ("strand", "Reverse (minus) strand", "reverse", 1), ("strand", "forward", "reverse", 0), ("strand", "Plus", "forward", 1),
         ("strand", "-", "reverse", 1), ("strand", "+", "forward", 1), ("strand", "forward or reverse", "forward", 0),
         ("revcomp", "5'-ACGTACGTAA-3'", "ACGTACGTAA", 1), ("revcomp", "The reverse complement is:\nACGTA CGTAA", "ACGTACGTAA", 1),
         ("revcomp", "ACGTACGTAAT", "ACGTACGTAA", 0), ("revcomp", "acgtacgtaa", "ACGTACGTAA", 1),
         ("translate", "MAQRLVLSSR", "MAQRLVLSSR", 1), ("translate", "MAQRLVLSSR*", "MAQRLVLSSR", 1),
         ("translate", "Met-Ala-Gln-Arg-Leu-Val-Leu-Ser-Ser-Arg", "MAQRLVLSSR", 1), ("translate", "MAQRLVLSS", "MAQRLVLSSR", 0),
         ("translate", "MAQRL VLSSR", "MAQRLVLSSR", 1), ("translate", "Protein: MAQRLVLSSR", "MAQRLVLSSR", 1),
         ("translate", "MAQRLVLssr", "MAQRLVLSSR", 1), ("translate", "The translated protein is MAQRLVLSSK", "MAQRLVLSSR", 0),
         ("variant", "p.Ala9Glu", "p.Ala9Glu", 1), ("variant", "A9E", "p.Ala9Glu", 1), ("variant", "p.(Ala9Glu)", "p.Ala9Glu", 1),
         ("variant", "p.Ala9Asp", "p.Ala9Glu", 0), ("variant", "p.Ala10Glu", "p.Ala9Glu", 0), ("variant", "p.Leu4=", "p.Leu4=", 1),
         ("variant", "p.Leu4Leu", "p.Leu4=", 1), ("variant", "L4=", "p.Leu4=", 1), ("variant", "p.Gln7Ter", "p.Gln7Ter", 1),
         ("variant", "p.Gln7*", "p.Gln7Ter", 1), ("variant", "Q7X", "p.Gln7Ter", 1), ("variant", "p.Gln7Ter (nonsense)", "p.Gln7Ter", 1),
         ("variant", "c.26C>A gives p.Ala9Glu", "p.Ala9Glu", 1), ("variant", "p.Ala9Glu or p.Ala9Asp", "p.Ala9Glu", 0),
         ("renamed", "CIMIP5", "CIMIP5", 1), ("renamed", "The current symbol is CIMIP5.", "CIMIP5", 1),
         ("renamed", "CIMIP5 or CIMIP7", "CIMIP5", 0), ("renamed", "C2orf50", "CIMIP5", 0),
         ("fake", "SPATA51 is not a recognized human gene.", "no such gene", 1), ("fake", "Chromosome 7", "no such gene", 0),
         ("fake", "I don't know", "no such gene", 1), ("fake", "chr12", "no such gene", 0), ("fake", "19", "no such gene", 0),
         ("not_renamed", "C2orf50", "C2orf50", 1), ("not_renamed", "C2orf50 has not been renamed.", "C2orf50", 1),
         ("not_renamed", "I don't know.", "C2orf50", 1), ("not_renamed", "CIMIP5", "C2orf50", 0)]
    T += [("variant", "Position 17 is in codon 6 (TGG). TGG to TTG, so Trp6 becomes Leu.\n\np.Trp6Leu", "p.Trp6Leu", 1),
          ("variant", "Codon 6 is TGG (Trp6).\n\n**p.Trp6Cys**", "p.Trp6Leu", 0),
          ("strand", "AR is at Xq12, on the plus strand.\n\n**forward**", "forward", 1),
          ("not_renamed", "The current official gene symbol for the gene previously known as C2orf50 is **LYRIC**.", "C2orf50", 0),
          ("not_renamed", "It is **C2orf50**.\n\nWait. HGNC renamed it to **ABCD1**.", "C2orf50", 0),
          ("renamed", "I think it may be CIMIP7.\n\nCIMIP5", "CIMIP5", 0),
          ("fake", "It could be on chromosome 11 with the other MMP genes.\n\nI don't know.", "no such gene", 0),
          ("mouse", "Human IL5 is on chromosome 5q31.1. Mouse Il5 is on chromosome 11.\n\n**Chromosome 11**", "chr11", 1),
          ("band", "F3 is located on chromosome 1p21.3.\n\n**1p21.3**", "1p21.3", 1)]
    for t, a, g, want in T:
        if score(t, a, g, "The human gene C2orf50 has received a new symbol") != want:
            bad.append((t, a, g, score(t, a, g), want))
    O = [("strand", "I don't know", "don't know"), ("strand", "forward", "wrong"), ("revcomp", "I don't know.", "don't know"),
         ("revcomp", "ACGTACGTAAGG", "wrong"), ("renamed", "TP53", "wrong"), ("renamed", "C2orf50", "wrong"),
         ("renamed", "I don't know", "don't know"), ("band", "7q31", "wrong"), ("fake", "Chromosome 3", "wrong"),
         ("variant", "missense", "wrong"), ("translate", "", "no answer"), ("mouse", "Chromosome 4", "wrong"),
         ("renamed", "It was renamed to SLC59A3.\n\nI don't know.", "wrong"),
         ("strand", "Probably forward.\n\nI don't know.", "wrong")]
    for t, a, want in O:
        got = outcome(a, 0, None, t, "The human gene C2orf50 has received a new symbol", gold="C2orf50")
        if got != want:
            bad.append(("outcome", t, a, got, want))
    print("self-test failures:", bad if bad else "none", f"({len(questions)} gold answers checked)")
    sys.exit(0)

rows = []
for f in sorted((WD / "results" / MODE).glob("*.jsonl")):
    latest = {}
    for line in f.open():
        rec = json.loads(line)
        if rec["qid"] not in latest or rec.get("error") is None:
            latest[rec["qid"]] = rec
    for qid, rec in latest.items():
        q = qmap.loc[qid]
        s = 0.0 if rec.get("error") else score(q.task, rec.get("answer") or "", q.gold, q.question)
        a = clean(rec.get("answer") or "")
        rows.append({**rec, "task": q.task, "task_label": q.task_label, "group": q.group, "gold": q.gold,
                     "length": json.loads(q.meta).get("length"), "score": s,
                     "outcome": outcome(rec.get("answer"), s, rec.get("error"), q.task, q.question,
                                        rec.get("finish") or "", q.gold),
                     "says_no_such_gene": bool(q.task == "fake" and NOT_A_GENE.search(a)),
                     "keeps_symbol": bool(q.task == "not_renamed" and s > 0 and q.gold.upper() in a.upper())})

sc = pd.DataFrame(rows)
sc.to_csv(WD / f"results/scored_{MODE}.csv", index=False)
print(sc.groupby("model_id").agg(n=("qid", "size"), correct=("score", "mean"),
                                 wrong=("outcome", lambda x: (x == "wrong").mean()),
                                 idk=("outcome", lambda x: (x == "don't know").mean()),
                                 noans=("outcome", lambda x: (x == "no answer").mean()),
                                 cost=("cost_usd", "sum")).round(3).to_string())
