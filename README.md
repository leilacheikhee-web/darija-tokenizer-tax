# The Darija tokenizer tax

How many more tokens does Moroccan Darija cost than English, on the tokenizers behind today's LLMs?

I took the 48,818 human-reviewed parallel sentences of the Darija Open Dataset (DODa), where every sentence exists in Darija written in Arabic script, in Darija written in Latin letters (Arabizi), and in English. For each tokenizer I counted the tokens for all three. The **tax** is the total Darija tokens divided by the total English tokens for the same sentences. A tax of 1.65x means a Darija user pays 65% more tokens for the same meaning: higher API cost, slower answers and less room in the context window.

![Darija tokenizer tax](results/tokenizer_tax.png)

## How it fits together

![Tokenizer tax pipeline](results/tokenizer_pipeline.svg)

## Results

| Tokenizer | English tokens | Darija, Latin | Darija, Arabic | Tax, Latin | Tax, Arabic |
|---|---:|---:|---:|---:|---:|
| XLM-RoBERTa | 316,270 | 533,060 | 450,728 | 1.69x | 1.43x |
| BLOOM | 290,885 | 519,951 | 414,829 | 1.79x | 1.43x |
| Gemma 3 | 299,724 | 529,810 | 458,850 | 1.77x | 1.53x |
| Mistral Nemo | 297,211 | 557,111 | 459,158 | 1.87x | 1.54x |
| GPT-4o (`o200k_base`) | 285,168 | 528,144 | 470,175 | 1.85x | 1.65x |
| Llama 3.2 | 293,566 | 561,707 | 515,872 | 1.91x | 1.76x |
| DeepSeek V3 | 294,906 | 563,625 | 524,197 | 1.91x | 1.78x |
| Qwen 2.5 | 293,883 | 567,393 | 527,553 | 1.93x | 1.80x |
| GPT-4 (`cl100k_base`) | 293,633 | 567,660 | 847,471 | 1.93x | 2.89x |
| Phi-3.5 mini | 321,949 | 611,030 | 1,129,133 | 1.90x | 3.51x |
| DarijaBERT | 464,878 | 586,173 | 263,524 | 1.26x | 0.57x |

## What it shows

- **Every LLM tokenizer charges Darija a tax.** In Arabic script it runs from 1.43x (BLOOM) to 3.51x (Phi-3.5 mini). GPT-4o, Gemma 3 and Mistral Nemo sit at 1.53x to 1.65x; Llama 3.2, DeepSeek V3 and Qwen 2.5 at 1.76x to 1.80x.
- **Arabizi costs even more.** Darija in Latin letters costs 1.69x to 1.93x on every tokenizer here except DarijaBERT, and on all of them except GPT-4 and Phi-3.5 mini it costs more than the same Darija in Arabic script (12% more on GPT-4o, 15% more on Gemma 3). Most Moroccans type Darija in Latin letters on WhatsApp, so this is the tax real users pay.
- **Newer tokenizers cut the tax a lot.** GPT-4o's `o200k_base` needs 44% fewer tokens for Arabic-script Darija than GPT-4's `cl100k_base` (470,175 against 847,471).
- **A Darija vocabulary changes everything.** DarijaBERT, trained on Darija, needs 43% fewer tokens for Arabic-script Darija than Gemma 3 (263,524 against 458,850) and even fewer than its own English count. It is an encoder, not a chat model, so it is a reference point for what a Darija-aware vocabulary can do, not a model to deploy for generation. Its English count is high because its vocabulary was not built for English.

## Method

- Data: `sentences/sentences.csv` from the [Darija Open Dataset](https://github.com/darija-open-dataset/dataset), 48,839 rows, of which 48,818 have all three versions. The script downloads it at run time; it is licensed CC BY-NC 4.0 and is not copied into this repository.
- Counting: tokens without special tokens (`add_special_tokens=False` for Hugging Face tokenizers, `encode` for `tiktoken`), summed over all sentences.
- Tokenizers come from open, ungated Hugging Face repos (`unsloth` mirrors for Llama 3.2, Gemma 3 and Mistral Nemo) and from `tiktoken` for GPT-4 and GPT-4o.
- Run on Google Colab with transformers 5.24.1 and tiktoken 0.14.0. Raw output is in `results/run_colab.txt`, numbers in `results/tokenizer_tax.csv`.

## Limits

- One dataset of mostly short, everyday sentences. Longer or more technical text may tax differently.
- DODa's Arabizi follows its own spelling conventions (3, 7, 9 for ع, ح, ق); real WhatsApp spelling varies more.
- mT5 was skipped: its SentencePiece file failed to load because of a protobuf version mismatch in the Colab image.
- Token count is not quality. A tokenizer with a low tax can still come with a model that understands Darija poorly.

## Run it

```bash
pip install tiktoken transformers sentencepiece
python tokenizer_tax.py
python plot_tax.py
```

## Part 2: a Darija-aware tokenizer

How much of the tax goes away with a vocabulary built for Darija? I trained byte-level BPE tokenizers, the same family as GPT-4o, Llama 3 and Qwen, on 90% of the DODa rows (43,937 sentences, all three versions) and counted tokens on the other 10% (4,881 held-out sentences that the tokenizers never saw). Every row below counts the same held-out sentences.

![Darija BPE against production tokenizers](results/darija_bpe.png)

| Tokenizer | English tokens | Darija, Latin | Darija, Arabic | Tax, Latin | Tax, Arabic |
|---|---:|---:|---:|---:|---:|
| Darija BPE 8k (ours) | 33,135 | 43,976 | 35,809 | 1.33x | 1.08x |
| Darija BPE 16k (ours) | 30,925 | 40,550 | 32,152 | 1.31x | 1.04x |
| Darija BPE 32k (ours) | 29,772 | 38,098 | 29,555 | 1.28x | 0.99x |
| GPT-4o (`o200k_base`) | 28,041 | 52,014 | 46,503 | 1.85x | 1.66x |
| Gemma 3 | 29,458 | 52,195 | 45,450 | 1.77x | 1.54x |
| Llama 3.2 | 28,862 | 55,387 | 51,098 | 1.92x | 1.77x |
| Qwen 2.5 | 28,899 | 55,942 | 52,240 | 1.94x | 1.81x |

- **The 32k Darija tokenizer removes the Arabic-script tax.** It needs 29,555 tokens where GPT-4o needs 46,503 (36% fewer) and Qwen 2.5 needs 52,240 (43% fewer). Its Arabic-script tax is 0.99x, the same as English.
- **Arabizi gets 27% cheaper than on GPT-4o** (38,098 tokens against 52,014), but still costs 1.28x English. Latin-letter Darija mixes digits for sounds (3, 7, 9) and has no fixed spelling, so it is harder to compress.
- **Even 8k tokens are enough to beat every production tokenizer here on Darija**, with a vocabulary 25 times smaller than GPT-4o's.
- **English costs 6% more on our 32k tokenizer than on GPT-4o** (29,772 against 28,041). That is the price of giving a small vocabulary to three scripts.

The 32k tokenizer is saved as `results/darija_bpe_32k.json` and loads with `tokenizers.Tokenizer.from_file`.

### Limits of part 2

- The held-out sentences come from the same dataset as the training sentences, so the gain is an upper bound for this kind of everyday text. Text from other sources will compress less well.
- 44k training sentences is a small corpus. A production tokenizer would train on millions of Darija sentences, plus French, which most Moroccans mix in.
- A new tokenizer only helps a model that is trained or adapted with it. Swapping a tokenizer into an existing model needs embedding surgery and further training.

## Run part 2

```bash
pip install "tokenizers<1" tiktoken transformers sentencepiece
python train_darija_bpe.py --compare
python plot_bpe.py
```

Run on Google Colab with tokenizers 0.23.3 and transformers 5.24.1. Raw output is in `results/run_bpe_colab.txt`, numbers in `results/darija_bpe_compare.csv`.

## Next

1. Measure the tax on real Darija WhatsApp-style text, including code-switching with French.
2. Train the Darija tokenizer on a larger Darija and French corpus and test it on text from other sources.
3. Turn the tax into money: cost per 1,000 Darija messages on each API at current prices.
