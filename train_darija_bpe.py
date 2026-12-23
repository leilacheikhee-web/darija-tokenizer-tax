"""train_darija_bpe.py: train a Darija-aware byte-level BPE tokenizer on DODa and measure its tax.

Splits the 48,818 complete DODa rows 90/10 with a fixed seed, trains byte-level BPE
tokenizers (the same family as GPT-4o, Llama 3 and Qwen) on the training split only,
then counts tokens on the held-out 10% for English, Darija in Latin letters and Darija
in Arabic script. With --compare it also counts the same held-out sentences on a few
production tokenizers so every number in the table comes from the same sentences.

Usage:
    pip install "tokenizers<1"
    python train_darija_bpe.py                 # train and score our tokenizers
    pip install tiktoken transformers sentencepiece
    python train_darija_bpe.py --compare       # add GPT-4o, Gemma 3, Llama 3.2, Qwen 2.5
"""
import argparse
import csv
import io
import os
import random
import sys
import urllib.request

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
DODA_URL = "https://raw.githubusercontent.com/darija-open-dataset/dataset/main/sentences/sentences.csv"
VOCAB_SIZES = (8000, 16000, 32000)
SEED = 0
TEST_SHARE = 0.10


def load_rows():
    local = os.path.join(HERE, "sentences.csv")
    if os.path.exists(local):
        with open(local, encoding="utf-8") as f:
            text = f.read()
    else:
        with urllib.request.urlopen(DODA_URL, timeout=60) as r:
            text = r.read().decode("utf-8")
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        lat, eng, ar = (r.get("darija") or "").strip(), (r.get("eng") or "").strip(), (r.get("darija_ar") or "").strip()
        if lat and eng and ar:
            rows.append((eng, lat, ar))
    return rows


def split(rows):
    rows = list(rows)
    random.Random(SEED).shuffle(rows)
    n_test = int(len(rows) * TEST_SHARE)
    return rows[n_test:], rows[:n_test]


def train_bpe(train_rows, vocab_size):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    def corpus():
        for eng, lat, ar in train_rows:
            yield eng
            yield lat
            yield ar

    tok.train_from_iterator(corpus(), trainer=trainer, length=3 * len(train_rows))
    return tok


def count_ours(tok, texts):
    return sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False))


def reference_counters():
    out = []
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        out.append(("GPT-4o (o200k_base)", lambda ts, e=enc: sum(len(e.encode(t)) for t in ts)))
    except Exception as ex:  # noqa: BLE001
        print(f"skip GPT-4o: {type(ex).__name__}: {ex}"[:200], file=sys.stderr)
    try:
        from transformers import AutoTokenizer
    except Exception as ex:  # noqa: BLE001
        print(f"skip Hugging Face tokenizers: {ex}"[:200], file=sys.stderr)
        return out
    for name, repo in (
        ("Gemma 3", "unsloth/gemma-3-1b-it"),
        ("Llama 3.2", "unsloth/Llama-3.2-1B-Instruct"),
        ("Qwen 2.5", "Qwen/Qwen2.5-7B-Instruct"),
    ):
        try:
            t = AutoTokenizer.from_pretrained(repo)
            out.append((name, lambda ts, t=t: sum(len(x) for x in t(ts, add_special_tokens=False)["input_ids"])))
        except Exception as ex:  # noqa: BLE001
            print(f"skip {name}: {type(ex).__name__}: {ex}"[:200], file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="also score production tokenizers on the same test split")
    args = ap.parse_args()

    rows = load_rows()
    train_rows, test_rows = split(rows)
    print(f"DODa complete rows: {len(rows)}  train: {len(train_rows)}  held-out test: {len(test_rows)}")
    eng = [r[0] for r in test_rows]
    lat = [r[1] for r in test_rows]
    ar = [r[2] for r in test_rows]

    results = []
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for v in VOCAB_SIZES:
        tok = train_bpe(train_rows, v)
        name = f"Darija BPE {v // 1000}k (ours)"
        results.append((name, count_ours(tok, eng), count_ours(tok, lat), count_ours(tok, ar)))
        if v == max(VOCAB_SIZES):
            tok.save(os.path.join(HERE, "results", f"darija_bpe_{v // 1000}k.json"))
    if args.compare:
        for name, fn in reference_counters():
            results.append((name, fn(eng), fn(lat), fn(ar)))

    header = ["tokenizer", "eng_tokens", "darija_latin_tokens", "darija_arabic_tokens", "tax_latin", "tax_arabic",
              "tokens_per_sentence_latin", "tokens_per_sentence_arabic"]
    out_rows = []
    n = len(test_rows)
    for name, e, l, a in results:
        out_rows.append([name, e, l, a, round(l / e, 4), round(a / e, 4), round(l / n, 3), round(a / n, 3)])
    csv_name = "darija_bpe_compare.csv" if args.compare else "darija_bpe.csv"
    with open(os.path.join(HERE, "results", csv_name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(out_rows)

    print(f"\n{'tokenizer':26s} {'eng tok':>8s} {'latin tok':>10s} {'arabic tok':>11s} {'tax latin':>10s} {'tax arabic':>11s}")
    for r in out_rows:
        print(f"{r[0]:26s} {r[1]:8,d} {r[2]:10,d} {r[3]:11,d} {r[4]:10.2f} {r[5]:11.2f}")


if __name__ == "__main__":
    main()
