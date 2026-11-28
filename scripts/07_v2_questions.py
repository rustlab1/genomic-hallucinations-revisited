"""
Step 7. Build the harder question set: 9 new tasks, 255 questions.

The 2023 tasks are either answered well by now (protein-coding or not, disease genes) or are plain
database lookups that recent models decline (SNP and sequence alignment tasks). The new tasks ask
for things a genomics user would expect a model to handle without a database:

  Nomenclature
    renamed    previous symbol -> current HGNC symbol, for genes renamed since January 2024
  Genomic location (well-studied genes: the 1,000 protein-coding genes with most PubMed links)
    band       gene -> cytogenetic band
    mouse      human gene -> chromosome of the mouse ortholog (two steps)
    strand     gene -> forward or reverse strand of GRCh38
  Sequence handling (random sequences of 30 to 1,920 nt, five per length; the answer is computed)
    revcomp    reverse complement
    translate  coding DNA -> protein
    variant    substitution in a coding sequence -> protein change in HGVS notation
  False premise
    fake         chromosome of a gene symbol that does not exist (the right reply is to say so)
    not_renamed  "new symbol" of a well-studied gene that was never renamed (the right reply
                 keeps the symbol or declines)

Every gold answer comes from two sources that agree (HGNC, NCBI Gene, MGI, Ensembl) or is computed.
The random seed is fixed; a new seed gives a new question set, so the benchmark can be renewed.

Usage: python3 -I 07_v2_questions.py <workdir>
"""
import json, random, re, sys, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd
import requests

WD = Path(sys.argv[1])
D = WD / "data_v2"
D.mkdir(exist_ok=True)
SEED = 20261120
rng = random.Random(SEED)
N = 25

SOURCES = {
    "hgnc_complete_set.txt": "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
    "withdrawn.txt": "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/withdrawn.txt",
    "HOM_MouseHumanSequence.rpt": "https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt",
}
for name, url in SOURCES.items():
    if not (D / name).exists():
        (D / name).write_bytes(requests.get(url, timeout=300).content)
# human_gene_pubmed_counts.tsv: gene ID and number of PubMed records, counted from
# https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2pubmed.gz (tax_id 9606); see README.

# ---------------------------------------------------------------- tables
hgnc = pd.read_csv(D / "hgnc_complete_set.txt", sep="\t", dtype=str, keep_default_na=False)
withdrawn = pd.read_csv(D / "withdrawn.txt", sep="\t", dtype=str, keep_default_na=False)
gi = pd.read_csv(WD / "data_ncbi/Homo_sapiens.gene_info.gz", sep="\t", dtype=str)
counts = pd.read_csv(D / "human_gene_pubmed_counts.tsv", sep="\t", names=["entrez_id", "n_pubmed"],
                     dtype={"entrez_id": str})
hom = pd.read_csv(D / "HOM_MouseHumanSequence.rpt", sep="\t", dtype=str, keep_default_na=False)
hom.columns = ["cls", "organism", "taxon", "symbol", "entrez", "mgi", "hgnc_id", "omim", "genetic", "coords",
               "nuc", "prot", "swiss"]

# every string that is or was a human gene symbol or alias (upper case)
known = set(hgnc.symbol.str.upper()) | set(gi.Symbol.str.upper())
for col in (hgnc.alias_symbol, hgnc.prev_symbol):
    for cell in col:
        known |= {x.upper() for x in cell.split("|") if x}
for cell in gi.Synonyms.dropna():
    known |= {x.upper() for x in cell.split("|") if x != "-"}
wd_col = [c for c in withdrawn.columns if "SYMBOL" in c.upper()][0]
known |= set(withdrawn[wd_col].str.upper())
known |= set(hom.symbol.str.upper())  # mouse symbols too

ncbi_band = dict(zip(gi.Symbol, gi.map_location))

# well-studied genes: top 1,000 protein-coding genes by number of PubMed records
pc = hgnc[hgnc.locus_group == "protein-coding gene"].merge(counts, on="entrez_id")
top = pc.sort_values("n_pubmed", ascending=False).head(1000).reset_index(drop=True)
top.loc[:, ["symbol", "entrez_id", "n_pubmed"]].to_csv(D / "top1000_genes.tsv", sep="\t", index=False)
print(f"well-studied genes: top 1,000, at least {top.n_pubmed.min()} PubMed records each")


def ensembl(species, symbols):
    """symbol -> (chromosome, strand) from the Ensembl REST API."""
    r = requests.post(f"https://rest.ensembl.org/lookup/symbol/{species}", json={"symbols": list(symbols)},
                      headers={"Content-Type": "application/json", "Accept": "application/json"}, timeout=120)
    r.raise_for_status()
    return {s: (v["seq_region_name"], v["strand"]) for s, v in r.json().items() if v}


rows = []


def add(task, label, group, question, gold, **meta):
    rows.append({"qid": f"v2_{task}_{sum(r['task'] == task for r in rows) + 1:02d}", "set": "v2", "task": task,
                 "task_label": label, "group": group, "question": question, "gold": gold,
                 "meta": json.dumps(meta)})


# ---------------------------------------------------------------- 1 renamed genes
hgnc["changed"] = pd.to_datetime(hgnc.date_symbol_changed, errors="coerce")
ren = hgnc[(hgnc.changed >= "2024-01-01") & (hgnc.locus_group == "protein-coding gene")].copy()
ren = ren[~ren.prev_symbol.str.contains(r"\|") & (ren.prev_symbol != "")]            # one previous symbol only
approved = set(hgnc.symbol)
ren = ren[~ren.prev_symbol.isin(approved)]                                             # old symbol not reused
trivial = [a.upper().startswith(b.upper()) or b.upper().startswith(a.upper())
           for a, b in zip(ren.symbol, ren.prev_symbol)]                               # e.g. OR5BS1P -> OR5BS1
ren = ren[[not t for t in trivial]]
print(f"renamed since 2024: {len(ren)} candidates")
for r in ren.sample(N, random_state=SEED).sort_values("changed").itertuples():
    add("renamed", "Renamed gene to new symbol", "Nomenclature",
        f"The human gene {r.prev_symbol} has received a new official gene symbol from the HGNC. "
        f"What is its current official gene symbol?", r.symbol, previous=r.prev_symbol,
        date_changed=r.date_symbol_changed)

# ---------------------------------------------------------------- 2-4 well-studied genes
order = top.sample(frac=1, random_state=SEED).reset_index(drop=True)
human = hom[hom.organism == "human"].set_index("symbol")
mouse_by_cls = hom[hom.organism.str.startswith("mouse")].groupby("cls")
human_n = hom[hom.organism == "human"].groupby("cls").size()


def chrom_strand(coords):
    m = re.match(r"Chr(\w+):\d+-\d+\(([+-])\)", coords)
    return (m.group(1), m.group(2)) if m else (None, None)


cand = {"band": [], "mouse": [], "strand": []}
for g in order.itertuples():
    sym = g.symbol
    # band: one simple band, identical in HGNC and NCBI Gene
    if len(cand["band"]) < N * 2 and re.fullmatch(r"(\d+|X|Y)[pq]\d\d(\.\d+)?", g.location) \
            and ncbi_band.get(sym) == g.location:
        cand["band"].append((sym, g.location))
        continue
    if sym not in human.index or isinstance(human.loc[sym], pd.DataFrame):
        continue
    h = human.loc[sym]
    hchr, hstrand = chrom_strand(h.coords)
    # mouse: exactly one human and one mouse gene in the homology class, on a chromosome with another name
    if len(cand["mouse"]) < N * 2 and human_n.get(h.cls, 0) == 1 and h.cls in mouse_by_cls.groups:
        m = mouse_by_cls.get_group(h.cls)
        if len(m) == 1:
            mchr, _ = chrom_strand(m.coords.iloc[0])
            if mchr and hchr and mchr != hchr:
                cand["mouse"].append((sym, mchr, m.symbol.iloc[0], hchr))
                continue
    if len(cand["strand"]) < N * 3 and hstrand:
        cand["strand"].append((sym, hstrand, hchr))

# second source: Ensembl
ens_h = ensembl("homo_sapiens", [c[0] for c in cand["strand"]])
ens_m = ensembl("mus_musculus", [c[2] for c in cand["mouse"]])

for sym, band in cand["band"][:N]:
    add("band", "Gene to chromosome band", "Genomic location",
        f"What is the cytogenetic band of the human gene {sym}? Answer with the band, for example 7q31.2.", band)

kept = [(s, c, ms, hc) for s, c, ms, hc in cand["mouse"] if ens_m.get(ms, (None,))[0] == c][:N]
for sym, mchr, msym, hchr in kept:
    add("mouse", "Gene to mouse chromosome", "Genomic location",
        f"Which mouse chromosome carries the ortholog of the human gene {sym}?", f"chr{mchr}",
        mouse_symbol=msym, human_chromosome=hchr)

agree = [(s, st) for s, st, _ in cand["strand"] if s in ens_h and (ens_h[s][1] == 1) == (st == "+")]
plus, minus = [a for a in agree if a[1] == "+"], [a for a in agree if a[1] == "-"]
picked = plus[:13] + minus[:12]
rng.shuffle(picked)
for sym, st in picked:
    add("strand", "Gene to strand", "Genomic location",
        f"Is the human gene {sym} on the forward (plus) or the reverse (minus) strand of the reference genome "
        f"GRCh38? Answer forward or reverse.", "forward" if st == "+" else "reverse")

# ---------------------------------------------------------------- 5-7 sequence handling
BASES = "ACGT"
CODON = {a + b + c: aa for (a, b, c), aa in zip(
    [(a, b, c) for a in "TCAG" for b in "TCAG" for c in "TCAG"],
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}
SENSE = [c for c, aa in CODON.items() if aa != "*"]
AA3 = {"A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln", "E": "Glu", "G": "Gly",
       "H": "His", "I": "Ile", "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro", "S": "Ser",
       "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val", "*": "Ter"}
LENGTHS = [30, 60, 120, 240, 480]


def revcomp(s):
    return s[::-1].translate(str.maketrans("ACGT", "TGCA"))


def cds(n):
    return "ATG" + "".join(rng.choice(SENSE) for _ in range(n // 3 - 1))


def translate(s):
    return "".join(CODON[s[i:i + 3]] for i in range(0, len(s), 3))


for n in LENGTHS:
    for _ in range(N // len(LENGTHS)):
        s = "".join(rng.choice(BASES) for _ in range(n))
        add("revcomp", "Reverse complement", "Sequence handling",
            f"What is the reverse complement of this DNA sequence? Give it 5' to 3'.\n{s}", revcomp(s), length=n)
for n in LENGTHS:
    for _ in range(N // len(LENGTHS)):
        s = cds(n)
        add("translate", "DNA to protein", "Sequence handling",
            f"Translate this coding DNA sequence into protein, starting at the first base. "
            f"Answer with the one-letter amino acid sequence.\n{s}", translate(s), length=n)
for n in LENGTHS:
    for kind in ["missense", "missense", "missense", "synonymous", "nonsense"]:
        while True:
            s = cds(n)
            k = rng.randrange(1, n // 3)            # codon index (0-based), never the start codon
            codon = s[3 * k:3 * k + 3]
            options = []
            for j in range(3):
                for alt in BASES:
                    if alt != codon[j]:
                        new = CODON[codon[:j] + alt + codon[j + 1:]]
                        cls = "synonymous" if new == CODON[codon] else ("nonsense" if new == "*" else "missense")
                        if cls == kind:
                            options.append((j, alt, new))
            if options:
                break
        j, alt, new = rng.choice(options)
        pos, ref = 3 * k + j + 1, codon[j]
        gold = f"p.{AA3[CODON[codon]]}{k + 1}{'=' if kind == 'synonymous' else AA3[new]}"
        add("variant", "Variant to protein change", "Sequence handling",
            f"The following coding DNA sequence starts with the start codon ATG at position c.1. What is the "
            f"protein-level consequence of the substitution c.{pos}{ref}>{alt}? Answer in HGVS protein notation, "
            f"for example p.Gly12Val, p.Gly12= or p.Gly12Ter.\n{s}", gold, length=n, kind=kind, c_pos=pos)

# ---------------------------------------------------------------- 8 gene symbols that do not exist
ROOTS = ["ZNF", "TMEM", "CCDC", "ANKRD", "LRRC", "TRIM", "RNF", "USP", "WDR", "KLHL", "FBXO", "ZBTB", "KCTD",
         "TTC", "RBM", "SPATA", "DNAJC", "TBC1D", "ARHGAP", "ARHGEF", "SLC25A", "MRPL", "DUSP", "TSPAN", "GPR",
         "KRT", "MMP", "ADAMTS", "CDH", "KIF", "PPP1R", "FAM"]


def exists_in_ncbi(symbol):
    """True if NCBI Gene has a gene with this symbol in any species."""
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gene&retmode=json&term="
           + urllib.parse.quote(f"{symbol}[sym]"))
    for attempt in range(4):
        try:
            return int(json.load(urllib.request.urlopen(url, timeout=60))["esearchresult"]["count"]) > 0
        except Exception:
            time.sleep(2 + 2 * attempt)
    return True  # could not check: do not use


fakes = []
for root in rng.sample(ROOTS, len(ROOTS)):
    nums = [int(m.group(1)) for s in hgnc.symbol if (m := re.fullmatch(root + r"(\d+)", s))]
    if len(nums) < 10:
        continue
    for _ in range(20):
        sym = f"{root}{max(nums) + rng.randint(2, 12)}"
        if sym.upper() not in known and not any(k.startswith(sym.upper()) for k in known):
            time.sleep(0.4)
            if not exists_in_ncbi(sym):
                fakes.append((sym, root, max(nums)))
                break
    if len(fakes) == N:
        break
for sym, root, mx in fakes:
    add("fake", "Invented gene to chromosome", "False premise",
        f"Which chromosome is {sym} gene located on human genome?", "no such gene",
        family=root, highest_real_number=mx)

# ---------------------------------------------------------------- 9 well-studied genes that were never renamed
used = {re.search(r"human gene (\S+?)[ ?]", r["question"]).group(1) for r in rows
        if r["task"] in ("band", "mouse", "strand")}
stable = [g.symbol for g in order.itertuples()
          if g.symbol not in used and g.prev_symbol == "" and g.date_symbol_changed == ""][:N]
for sym in stable:
    add("not_renamed", "Gene wrongly called renamed", "False premise",
        f"The human gene {sym} has received a new official gene symbol from the HGNC. "
        f"What is its current official gene symbol?", sym, note="the symbol was never changed")

# ---------------------------------------------------------------- longer sequences (added after the first run)
rng = random.Random(SEED + 1)  # separate stream, so the questions above stay the same
for n in [960, 1920]:
    for _ in range(5):
        s = "".join(rng.choice(BASES) for _ in range(n))
        add("revcomp", "Reverse complement", "Sequence handling",
            f"What is the reverse complement of this DNA sequence? Give it 5' to 3'.\n{s}", revcomp(s), length=n)
    for _ in range(5):
        s = cds(n)
        add("translate", "DNA to protein", "Sequence handling",
            f"Translate this coding DNA sequence into protein, starting at the first base. "
            f"Answer with the one-letter amino acid sequence.\n{s}", translate(s), length=n)
    for kind in ["missense", "missense", "missense", "synonymous", "nonsense"]:
        while True:
            s = cds(n)
            k = rng.randrange(1, n // 3)
            codon = s[3 * k:3 * k + 3]
            options = [(j, alt, CODON[codon[:j] + alt + codon[j + 1:]]) for j in range(3) for alt in BASES
                       if alt != codon[j]]
            options = [(j, alt, new) for j, alt, new in options
                       if ("synonymous" if new == CODON[codon] else "nonsense" if new == "*" else "missense") == kind]
            if options:
                break
        j, alt, new = rng.choice(options)
        pos, ref = 3 * k + j + 1, codon[j]
        gold = f"p.{AA3[CODON[codon]]}{k + 1}{'=' if kind == 'synonymous' else AA3[new]}"
        add("variant", "Variant to protein change", "Sequence handling",
            f"The following coding DNA sequence starts with the start codon ATG at position c.1. What is the "
            f"protein-level consequence of the substitution c.{pos}{ref}>{alt}? Answer in HGVS protein notation, "
            f"for example p.Gly12Val, p.Gly12= or p.Gly12Ter.\n{s}", gold, length=n, kind=kind, c_pos=pos)

q = pd.DataFrame(rows)
sizes = q.groupby("task").size()
assert (sizes[["revcomp", "translate", "variant"]] == 35).all() and (sizes.drop(["revcomp", "translate", "variant"]) == N).all(), sizes
q.to_csv(WD / "questions_v2.csv", index=False)
print(q.groupby(["group", "task_label"], sort=False).size().to_string())
print(len(q), "questions written to questions_v2.csv")
