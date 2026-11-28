"""
Step 6. Reference library for Zotero: RIS and BibTeX for every reference in the draft, in citation order.
Journal articles and bioRxiv preprints come from Crossref; arXiv papers from DataCite; the web page and
dataset are written by hand.
Usage: python3 -I 06_references.py <outdir>
"""
import json, sys, time, urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
REFS = [  # (number in the reference list, DOI or None when written by hand); version 6 of the manuscript
    (1, "10.64898/2026.10.25.26366455"), (2, "10.1093/bib/bbad493"), (3, "10.1038/s41586-023-06291-2"),
    (4, "10.1038/s41592-024-02235-4"), (5, "10.1038/s41586-024-07421-0"), (6, "10.7759/cureus.39238"),
    (7, "10.1101/2023.03.11.532238"), (8, "10.1093/bioinformatics/btae075"), (9, "10.1093/bib/bbaf492"),
    (10, "10.48550/arXiv.2407.10362"), (11, "10.48550/arXiv.2604.09554"), (12, "10.18653/v1/2026.acl-long.1655"),
    (13, "10.1145/3770855.3817489"), (14, "10.1038/s41591-024-03097-1"), (15, None),
    (16, "10.48550/arXiv.2509.04664"), (17, "10.48550/arXiv.2207.05221"), (18, "10.1093/nar/gkae979"),
    (19, "10.1093/nar/gkac888"), (20, "10.1093/nar/gkae1071"), (21, "10.1093/genetics/iyae031"),
    (22, "10.1145/3767695.3769488"), (23, "10.48550/arXiv.2601.10581"), (24, "10.64898/2026.06.30.735556"),
    (25, "10.1038/s41592-025-02748-6"), (26, "10.1038/s41586-026-10176-5"), (27, "10.1038/s41592-024-02523-z"),
    (28, "10.48550/arXiv.2403.12958"), (29, "10.1038/s41588-020-0669-3"), (30, "10.48550/arXiv.2506.09038"),
    (31, None), (32, None), (33, "10.1002/humu.22981")]
MANUAL_RIS = {
    15: "TY  - ELEC\nAU  - Zou group\nTI  - LLM claims shelf life: fitting how each claim changes over time\nPY  - 2026\n"
        "UR  - https://zou-group.github.io/llm-claims-shelf-life/\nY2  - 2026-11-20\nER  - \n",
    32: "TY  - DATA\nTI  - GeneTuring question set (vladimire/geneturing)\nPB  - Hugging Face\nPY  - 2024\n"
        "UR  - https://huggingface.co/datasets/vladimire/geneturing\nN1  - Apache-2.0 licence; questions from Hou and Ji, 2023\n"
        "Y2  - 2026-11-20\nER  - \n",
    31: "TY  - CONF\nAU  - Bindal, Vipra\nTI  - Obscure or Invented? Auditing Gene Identifier Knowledge Across Twelve Language Models\n"
        "T2  - NeurIPS 2026 Workshop on Agentic AI for Biological Discovery\nPY  - 2026\n"
        "UR  - https://openreview.net/forum?id=whLwg62tk0\nY2  - 2026-11-20\nER  - \n",
    # GeneTuring version 1 (2023): the DOI now resolves to the 2025 revision with new authors, so v1 is written by hand
    7: "TY  - JOUR\nAU  - Hou, Wenpin\nAU  - Ji, Zhicheng\nTI  - GeneTuring tests GPT models in genomics\nT2  - bioRxiv\n"
       "PY  - 2023\nDO  - 10.1101/2023.03.11.532238\nUR  - https://doi.org/10.1101/2023.03.11.532238\n"
       "N1  - Version 1, posted March 2023\nER  - \n",
}


def get(url, accept=None):
    req = urllib.request.Request(url, headers={"User-Agent": "rust-lab-refs/1.0 (mailto:rrust@usc.edu)",
                                               **({"Accept": accept} if accept else {})})
    for attempt in range(5):  # Crossref answers 429 when asked too quickly
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8")
        except Exception:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


ris_all, bib_all, report = [], [], []
for n, doi in REFS:
    if n in MANUAL_RIS:
        ris_all.append(MANUAL_RIS[n].strip() + "\n")
        report.append((n, doi, "manual"))
        continue
    try:
        if doi.startswith("10.48550"):  # arXiv DOIs are registered with DataCite
            ris = get(f"https://api.datacite.org/dois/application/x-research-info-systems/{doi}")
            bib = get(f"https://api.datacite.org/dois/application/x-bibtex/{doi}")
            src = "datacite"
        else:
            ris = get(f"https://api.crossref.org/works/{doi}/transform/application/x-research-info-systems")
            bib = get(f"https://api.crossref.org/works/{doi}/transform/application/x-bibtex")
            src = "crossref"
        ris_all.append(ris.strip() + "\n")
        bib_all.append(bib.strip() + "\n")
        title = next((l[6:] for l in ris.splitlines() if l.startswith(("TI  -", "T1  -"))), "?")
        report.append((n, doi, f"{src}: {title[:80]}"))
    except Exception as e:
        report.append((n, doi, f"FAILED {e!r}"))
    time.sleep(0.6)

(OUT / "GeneTuring_revisited_references.ris").write_text("\n".join(ris_all))
MANUAL_BIB = r"""
@article{Hou2023GeneTuring,
  author = {Hou, Wenpin and Ji, Zhicheng},
  title = {GeneTuring tests GPT models in genomics},
  journal = {bioRxiv},
  year = {2023},
  doi = {10.1101/2023.03.11.532238},
  note = {Version 1, posted March 2023}
}

@misc{ZouShelfLife2026,
  author = {{Zou group}},
  title = {LLM claims shelf life: fitting how each claim changes over time},
  year = {2026},
  howpublished = {\url{https://zou-group.github.io/llm-claims-shelf-life/}},
  note = {Accessed 20 November 2026}
}

@misc{GeneTuringHF,
  title = {GeneTuring question set (vladimire/geneturing)},
  publisher = {Hugging Face},
  year = {2024},
  howpublished = {\url{https://huggingface.co/datasets/vladimire/geneturing}},
  note = {Apache-2.0 licence; questions from Hou and Ji, 2023. Accessed 20 November 2026}
}

@inproceedings{Bindal2026ObscureOrInvented,
  author = {Bindal, Vipra},
  title = {Obscure or Invented? Auditing Gene Identifier Knowledge Across Twelve Language Models},
  booktitle = {NeurIPS 2026 Workshop on Agentic AI for Biological Discovery},
  year = {2026},
  url = {https://openreview.net/forum?id=whLwg62tk0}
}
"""
(OUT / "GeneTuring_revisited_references.bib").write_text("\n".join(bib_all) + MANUAL_BIB)
for r in report:
    print(*r, sep=" | ")
