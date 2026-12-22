"""tokenizer_tax.py: how many more tokens does Moroccan Darija cost than English?

Uses the human-reviewed parallel sentences of the Darija Open Dataset (DODa,
sentences/sentences.csv, CC BY-NC 4.0, downloaded at run time and not redistributed here).
Each row has the same sentence in Darija written in Latin letters (Arabizi), in Arabic script,
and in English. For every tokenizer we count tokens on all three and report the "tax":
total Darija tokens divided by total English tokens for the same sentences. A tax of 2.0
means a Darija user pays twice as many tokens, so twice the cost and half the context.

Run on Colab or any machine with internet:  pip install tiktoken transformers sentencepiece
then  python tokenizer_tax.py
"""
import csv
import io
import os
import sys
import urllib.request

DODA_URL = "https://raw.githubusercontent.com/darija-open-dataset/dataset/main/sentences/sentences.csv"
HERE = os.path.dirname(os.path.abspath(__file__))

# Open tokenizers only (no gated downloads). Name shown in the table -> how to load it.
TIKTOKEN = {
    "GPT-4o (o200k_base)": "o200k_base",
    "GPT-4 (cl100k_base)": "cl100k_base",
}
HF = {
    "Llama 3.2": "unsloth/Llama-3.2-1B-Instruct",
    "Gemma 3": "unsloth/gemma-3-1b-it",
    "Qwen 2.5": "Qwen/Qwen2.5-7B-Instruct",
    "DeepSeek V3": "deepseek-ai/DeepSeek-V3",
    "Mistral Nemo": "unsloth/Mistral-Nemo-Instruct-2407",
    "Phi-3.5 mini": "microsoft/Phi-3.5-mini-instruct",
    "BLOOM": "bigscience/bloom-560m",
    "XLM-RoBERTa": "FacebookAI/xlm-roberta-base",
    "mT5": "google/mt5-base",
    "DarijaBERT": "SI2M-Lab/DarijaBERT",
}


def load_doda():
    raw = urllib.request.urlopen(DODA_URL, timeout=60).read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    keep = [r for r in rows if r["darija"].strip() and r["eng"].strip() and r["darija_ar"].strip()]
    return keep, len(rows)


def counters():
    out = {}
    import tiktoken
    for name, enc in TIKTOKEN.items():
        e = tiktoken.get_encoding(enc)
        out[name] = (lambda e: lambda s: len(e.encode(s)))(e)
    from transformers import AutoTokenizer
    for name, repo in HF.items():
        try:
            tok = AutoTokenizer.from_pretrained(repo)
        except Exception as exc:  # report and skip a tokenizer that will not load
            print(f"skip {name} ({repo}): {type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr)
            continue
        out[name] = (lambda t: lambda s: len(t(s, add_special_tokens=False)["input_ids"]))(tok)
    return out


def main():
    rows, total = load_doda()
    print(f"DODa sentences: {total} rows, {len(rows)} with all three versions")
    eng_chars = sum(len(r["eng"]) for r in rows)
    lat_chars = sum(len(r["darija"]) for r in rows)
    ar_chars = sum(len(r["darija_ar"]) for r in rows)
    results = []
    for name, count in counters().items():
        e = sum(count(r["eng"]) for r in rows)
        lat = sum(count(r["darija"]) for r in rows)
        ar = sum(count(r["darija_ar"]) for r in rows)
        results.append({
            "tokenizer": name,
            "eng_tokens": e, "darija_latin_tokens": lat, "darija_arabic_tokens": ar,
            "tax_latin": lat / e, "tax_arabic": ar / e,
            "chars_per_token_eng": eng_chars / e,
            "chars_per_token_latin": lat_chars / lat,
            "chars_per_token_arabic": ar_chars / ar,
        })
    results.sort(key=lambda r: r["tax_arabic"])
    print(f"\n{'tokenizer':24} {'eng tok':>9} {'latin tok':>10} {'arabic tok':>11} {'tax latin':>10} {'tax arabic':>11}")
    for r in results:
        print(f"{r['tokenizer']:24} {r['eng_tokens']:>9,} {r['darija_latin_tokens']:>10,} "
              f"{r['darija_arabic_tokens']:>11,} {r['tax_latin']:>10.2f} {r['tax_arabic']:>11.2f}")
    with open(os.path.join(HERE, "tokenizer_tax.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        for r in results:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
