"""
Step 1. Build the two question sets.

  original : the 9 GeneTuring tasks used by GeneGPT (Jin et al. 2024), 50 questions each,
             with the published gold answer plus the answer NCBI gives today
             (gene symbols and annotations change; a model that gives today's answer
             should not be marked wrong).
  fresh    : new questions written from the same templates, drawn from NCBI Gene and dbSNP
             (6 tasks x 25). These were never part of any public benchmark, so they control
             for models having memorized GeneTuring.

Usage: python3 -I 01_prep_questions.py <workdir>
"""
import gzip, json, random, re, sys, time, urllib.request
from pathlib import Path
import pandas as pd

WD = Path(sys.argv[1])
random.seed(20261120)

# ---------------------------------------------------------------- NCBI Gene table
gi = pd.read_csv(WD / "data_ncbi/Homo_sapiens.gene_info.gz", sep="\t", dtype=str)
gi = gi.rename(columns={"#tax_id": "tax_id"})
gi["ensembl"] = gi.dbXrefs.str.findall(r"Ensembl:(ENSG\d+)")
sym2row = gi.set_index("Symbol", drop=False)
ens2sym = {}
for s, ens in zip(gi.Symbol, gi.ensembl):
    for e in ens:
        ens2sym.setdefault(e, set()).add(s)

# alias -> set of current symbols (synonyms are '|' separated)
alias2sym = {}
for s, syn in zip(gi.Symbol, gi.Synonyms):
    if syn != "-":
        for a in syn.split("|"):
            alias2sym.setdefault(a.upper(), set()).add(s)
symbols_upper = set(gi.Symbol.str.upper())


def chrom_of(sym):
    if sym in sym2row.index:
        c = sym2row.loc[sym, "chromosome"]
        c = c.iloc[0] if isinstance(c, pd.Series) else c
        return "chr" + c if re.fullmatch(r"\d+|X|Y|MT", c) else None
    return None


def is_coding(sym):
    if sym in sym2row.index:
        t = sym2row.loc[sym, "type_of_gene"]
        t = t.iloc[0] if isinstance(t, pd.Series) else t
        return t == "protein-coding"
    return None


# ---------------------------------------------------------------- dbSNP helper
def dbsnp(ids):
    """esummary for a list of rs numbers (ints). Returns {id: (chr, [genes])}."""
    out = {}
    for i in range(0, len(ids), 200):
        chunk = ",".join(str(x) for x in ids[i:i + 200])
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=snp&id={chunk}&retmode=json"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    res = json.load(r).get("result", {})
                break
            except Exception:
                time.sleep(2 + attempt * 3)
        else:
            continue
        for k in res.get("uids", []):
            rec = res[k]
            if rec.get("error"):
                continue
            genes = [g["name"] for g in rec.get("genes", [])]
            out[int(k)] = (rec.get("chr"), genes)
        time.sleep(0.4)  # stay under NCBI's 3 requests/second
    return out


# ---------------------------------------------------------------- original set
TASKS = ["Gene alias", "Gene name conversion", "Gene SNP association", "Gene location",
         "SNP location", "Gene disease association", "Protein-coding genes",
         "Human genome DNA aligment", "Multi-species DNA aligment"]
TASK_LABEL = {  # plain labels for figures and tables
    "Gene alias": "Gene alias", "Gene name conversion": "Ensembl ID to symbol",
    "Gene SNP association": "SNP to gene", "Gene location": "Gene to chromosome",
    "SNP location": "SNP to chromosome", "Gene disease association": "Disease to genes",
    "Protein-coding genes": "Protein-coding or not", "Human genome DNA aligment": "DNA to human genome",
    "Multi-species DNA aligment": "DNA to species"}

gt = pd.read_csv(WD / "data_raw/geneturing.csv", keep_default_na=False)
gt = gt[gt.module.isin(TASKS)].copy()
gt["gold"] = gt.goldstandard.replace({"NA": "FALSE"})  # protein-coding: NA means not coding

# today's answer from NCBI, for tasks where it can change
snp_ids = [int(re.search(r"rs(\d+)", q).group(1)) for q in gt.question if re.search(r"rs(\d+)", q)]
snp_now = dbsnp(snp_ids)
current = []
for _, r in gt.iterrows():
    q, m = r.question, r.module
    cur = ""
    if m == "Gene alias":
        a = re.search(r"symbol of (.+)\?$", q).group(1).upper()
        cur = "|".join(sorted(alias2sym.get(a, set())))
    elif m == "Gene name conversion":
        e = re.search(r"(ENSG\d+)", q).group(1)
        cur = "|".join(sorted(ens2sym.get(e, set())))
    elif m == "Gene location":
        s = re.search(r"Which chromosome is (.+) gene located", q).group(1)
        cur = chrom_of(s) or ""
    elif m == "Protein-coding genes":
        s = re.search(r"Is (.+) a protein-coding gene", q).group(1)
        c = is_coding(s)
        cur = "" if c is None else ("TRUE" if c else "FALSE")
    elif m in ("SNP location", "Gene SNP association"):
        rid = int(re.search(r"rs(\d+)", q).group(1))
        if rid in snp_now:
            ch, genes = snp_now[rid]
            cur = ("chr" + ch) if (m == "SNP location" and ch) else "|".join(genes)
    current.append(cur)
gt["gold_current"] = current
gt["set"] = "original"
gt["qid"] = "O" + gt.idx.astype(str).str.zfill(3)
gt["task"] = gt.module
orig = gt[["qid", "set", "task", "question", "gold", "gold_current"]]

# ---------------------------------------------------------------- fresh set
used = set(" ".join(orig.question).split())
N = 25
rows = []
ok_chr = gi.chromosome.str.fullmatch(r"\d+|X|Y")
pool = gi[ok_chr & (gi.Symbol.str.len() < 20)]

# gene alias: synonyms that point to exactly one gene and are not themselves a symbol
cands = []
for s, syn, st in zip(gi.Symbol, gi.Synonyms, gi.Nomenclature_status):
    if syn == "-" or st != "O":
        continue
    for a in syn.split("|"):
        A = a.upper()
        if (len(alias2sym[A]) == 1 and A not in symbols_upper and re.search(r"[A-Za-z]", a)
                and 3 <= len(a) <= 12 and a not in used and " " not in a):
            cands.append((a, s))
for a, s in random.sample(cands, N):
    rows.append(("Gene alias", f"What is the official gene symbol of {a}?", s))

# Ensembl ID -> symbol (one-to-one only)
ens_ok = [(e, next(iter(s))) for e, s in ens2sym.items() if len(s) == 1 and e not in used]
for e, s in random.sample(ens_ok, N):
    rows.append(("Gene name conversion", f"Convert {e} to official gene symbol.", s))

# gene -> chromosome (all gene types, like the original)
for _, g in pool[~pool.Symbol.isin(used)].sample(N, random_state=1).iterrows():
    rows.append(("Gene location", f"Which chromosome is {g.Symbol} gene located on human genome?",
                 "chr" + g.chromosome))

# protein-coding or not: same ratio as the original (14 coding / 36 not)
cod = pool[(pool.type_of_gene == "protein-coding") & ~pool.Symbol.isin(used)].sample(7, random_state=2)
non = pool[pool.type_of_gene.isin(["pseudo", "ncRNA"]) & ~pool.Symbol.isin(used)].sample(18, random_state=3)
for _, g in pd.concat([cod, non]).sample(frac=1, random_state=4).iterrows():
    rows.append(("Protein-coding genes", f"Is {g.Symbol} a protein-coding gene?",
                 "TRUE" if g.type_of_gene == "protein-coding" else "FALSE"))

# SNPs: random rs numbers in the same range as the original questions
rand_ids = random.sample(range(500_000_000, 1_600_000_000), 3000)
snp = dbsnp(rand_ids)
loc = [(i, "chr" + c) for i, (c, g) in snp.items() if c and re.fullmatch(r"\d+|X|Y", c)]
gen = [(i, g[0]) for i, (c, g) in snp.items() if c and len(g) == 1]
gen_pick = random.sample(gen, N)
loc_pick = random.sample([x for x in loc if x[0] not in {i for i, _ in gen_pick}], N)
for i, c in loc_pick:
    rows.append(("SNP location", f"Which chromosome does SNP rs{i} locate on human genome?", c))
for i, g in gen_pick:
    rows.append(("Gene SNP association", f"Which gene is SNP rs{i} associated with?", g))

fresh = pd.DataFrame(rows, columns=["task", "question", "gold"])
fresh["gold_current"] = fresh.gold
fresh["set"] = "fresh"
fresh["qid"] = ["F" + str(i).zfill(3) for i in range(len(fresh))]
fresh = fresh[orig.columns]

allq = pd.concat([orig, fresh], ignore_index=True)
allq["task_label"] = allq.task.map(TASK_LABEL)
allq.to_csv(WD / "questions.csv", index=False)

# report how many published gold answers differ from NCBI today
chk = orig[orig.task.isin(["Gene alias", "Gene name conversion", "Gene location",
                           "Protein-coding genes", "SNP location", "Gene SNP association"])]
diff = chk[[g not in c.split("|") for g, c in zip(chk.gold, chk.gold_current)]]
print("questions:", allq.groupby(["set", "task"]).size().to_dict())
print("published gold differs from NCBI today:", len(diff), "of", len(chk))
print(diff.groupby("task").size().to_dict())
print(diff.head(15).to_string())
