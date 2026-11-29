# Multilingual NLP: what a perplexity really measures

N-gram models, BLEU and decoding, written with no dependencies, to answer a question the coursework left open.

**Léo Mégret**  
MSc Computational Linguistics, Université Paris Cité

> **Repository status** — step 3 of 3.

---

## Why this repository

The lab that opened my multilingual NLP course asked us to train one language
model per language and compare their perplexities. The central question in the
brief was whether perplexities compare across languages.

I answered no, without being able to prove it. This repository is the proof.

The brief asked for 41 languages, 40,000 training sentences each and a KenLM
install. I do the opposite: five languages, a hand-written parallel corpus of 40
sentences, everything in the code. The result runs on a laptop and will still run
in ten years.

---

## Steps

| | Step | Modules | Tests | Detailed note (French) |
|---|---|---|---:|---|
| **1** | N-gram language models and perplexity | `src/corpus.py`, `src/ngrammes.py` | 18 | [`ngrammes-et-perplexite`](notes/ngrammes-et-perplexite.md) |
| **2** | BLEU: implementing the metric, then breaking it | `src/bleu.py` | 16 | [`bleu`](notes/bleu.md) |
| **3** | Decoding, and the beam search curse | `src/decodage.py` | 17 | [`decodage`](notes/decodage.md) |

**51** tests in total.

---

## What each step found

**1. N-gram language models and perplexity**  
Turkish gets the *best* perplexity (2.7) although it is the hardest language here — because it refuses to predict 80 % of its own words. The note documents the million-fold bug that led to this measurement.

**2. BLEU: implementing the metric, then breaking it**  
720 word permutations of one sentence average a BLEU of 75.22. The metric is largely blind to word order, which is exactly what it is used to judge.

**3. Decoding, and the beam search curse**  
A wider beam finds a more probable sequence and a worse translation. Length normalisation is not a trick; it is a correction of the objective.

---

## Running it

```bash
python -m src.decodage

python -m tests.test_ngrammes
python -m tests.test_bleu
python -m tests.test_decodage
```

---

## How I work

**Nothing to download.** The corpus is written into the code. All of my
Master's notebooks began with a `wget` to a university server or a Google Drive
mount. Two years later, half of them no longer run.

**Nothing is claimed without a measurement.** Every figure in this file
corresponds to a command you can re-run.

**Mistakes in my coursework are quoted, not erased.** Where a result I handed in
was wrong or incomplete, I say so and give the correct one.

**Negative results stay.** When an experiment shows the opposite of what I
expected, I write down what I found.

**The code is commented in French**, because that is the language I thought it
out in. The documentation is in English and in French.

---

*Français : [README_FR.md](README_FR.md)*
