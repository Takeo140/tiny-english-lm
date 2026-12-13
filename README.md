# tiny-english-lm — A Small Open-Weight English Language Model

A small character-level GRU language model, implemented with numpy only, with its trained weights published openly. Anyone can extend it and train or fine-tune it on their own text.

- Author: Takeo Yamamoto (GitHub: Takeo140)
- License: Apache-2.0
- Technical report: https://doi.org/10.5281/zenodo.25073798

## Model overview (v2)

- Architecture: character-level GRU (embedding dim 128, hidden dim 256, 2 layers)
- Parameters: 720,849
- Vocabulary: 81 characters (characters appearing in the training data)
- Dependencies: numpy only (Python 3)
- Weights file: `weights-v2.npz`, about 2.9 MB
- Training corpus: `corpus-v2.txt`, 2,670,557 characters

The original seed model is still included as `weights.npz` (86,271 parameters, embedding dim 64, hidden dim 128, 1 layer, trained on 72,278 characters of the author's own scripts in `corpus.txt`).

An honest note: v2 is about 8 times larger than the seed and trained on about 37 times as much text. It produces more real English words and more sentence-like fragments than the seed, but it is still not coherent English and cannot answer questions. It remains what it was designed to be: an evolvable open-weight seed that anyone can extend, fine-tune, and scale up.

## Design philosophy

Publish a small seed model that anyone can extend, fine-tune, and scale up.

- **Open weights**: the trained weights themselves are published under Apache-2.0. Anyone may use, modify, and redistribute them freely.
- **numpy only**: training and generation reproduce on any machine, with no special environment. The code is short enough to read whole and take over.
- **Dimensions separated as config**: hidden size, layer count, and embedding size are configuration, so the model can be enlarged and retrained.
- **Fine-tuning is the intended use**: start from the published weights and fine-tune on your own text; new characters are added to the vocabulary automatically. Growing the seed is the expected way to use it.
- **Documented format**: the architecture and weight format are documented so others can pick up development.

## Training data (v2)

`corpus-v2.txt` (2,670,557 characters) combines the author's own English podcast and radio scripts (`corpus.txt`, 72,278 characters) with public-domain English literature from Project Gutenberg:

- *Pride and Prejudice* by Jane Austen (1813), Project Gutenberg #1342 — 715,475 characters after cleaning
- *Alice's Adventures in Wonderland* by Lewis Carroll (1865), Project Gutenberg #11 — 144,381 characters
- *Frankenstein* by Mary Shelley (1818), Project Gutenberg #84 — 419,247 characters
- *The Adventures of Sherlock Holmes* by Arthur Conan Doyle (1892), Project Gutenberg #1661 — 562,107 characters
- *A Tale of Two Cities* by Charles Dickens (1859), Project Gutenberg #98 — 757,069 characters

Project Gutenberg headers and license footers were removed, smart quotes and dashes were normalized to ASCII, and illustration placeholders were stripped. All five works are in the public domain.

Training: 1,400 steps of batch 32 × sequence length 64 on CPU (Adam, learning rate 0.003 cosine-decayed to 0.0005, gradient clipping at 5.0). Loss went from 4.39 at the first step (2.75 averaged over the first 50 steps) to 1.33 averaged over the final 50 steps. The v2.1.0 weights received 200 further fine-tuning epochs on the same corpus, bringing the training loss to about 1.19. Note that this loss is not directly comparable to the seed model's 0.99, which was measured on its much smaller, heavily repeated script corpus.

## Generation examples (v2, temperature 0.7, seed 1)

```text
$ python3 generate.py --weights weights-v2.npz --prompt "The music" --length 200 --temperature 0.7 --seed 1
The music three life himself to you, as I should
know the street with Mr. Collins. Mary where I am some man who should call a long reflections which I did not well the situation with every redge you will
feel
```

```text
$ python3 generate.py --weights weights-v2.npz --prompt "It is a truth" --length 200 --temperature 0.7 --seed 1
It is a truth was in the house for supposed and tenderness of the
sharp of the distant of the exclamation and sister, and, all the sling of her mother--the Marquis. It was the spect with him which I was so satisfa
```

```text
$ python3 generate.py --weights weights-v2.npz --prompt "Hello, and welcome" --length 200 --temperature 0.7 --seed 1
Hello, and welcome who had all the land ordered.

"The majost singer the astoning was to him, my some satisfied he was from this best her note in his wine-shop all the whole hearts to himself in
the matchular perceive
```

Compared with the seed model, v2 uses a wider real vocabulary, reproduces dialogue punctuation and names from the novels, and keeps word shapes more often. Grammar and meaning still break down within a sentence or two. That is the honest state of a 720k-parameter character model trained for 1,400 steps.

## Usage

Generate with v2:

```bash
python3 generate.py --weights weights-v2.npz --prompt "The music" --length 200
python3 generate.py --weights weights-v2.npz --prompt "It is a truth" --length 200 --temperature 0.7 --seed 1
```

Generate with the original seed:

```bash
python3 generate.py --weights weights.npz --prompt "The music" --length 200
```

Train from scratch on your own text:

```bash
python3 train.py --data mytext.txt --out weights.npz
```

Fine-tune from the published v2 weights:

```bash
python3 train.py --data mytext.txt --init weights-v2.npz --out weights3.npz
```

Scale up further:

```bash
python3 train.py --data bigtext.txt --hidden 384 --layers 2 --embed 128 --out weights_big.npz
```

## Roadmap

1. **More data**: from the current ~2.7M characters to tens of millions of characters of rights-cleared English text. More data improves generation quality.
2. **Larger dimensions**: retrain with `--hidden 384 --layers 2`, then `--hidden 512 --layers 3`, scaling toward millions of parameters.
3. **GPU port**: numpy training is slow; port to PyTorch or similar for GPU training. The weight format is documented, so existing weights can be carried over.
4. **Tokenizer evolution**: from character-level to subword (BPE etc.) for better vocabulary efficiency and longer context.
5. **Architecture evolution**: from GRU to Transformer with longer context. The config and documented weight format carry over.

Each step can be done independently. Partial contributions — adding data only, scaling only, porting only — are welcome.

## Extending this model

- **Add data**: put your text in a UTF-8 file and pass it to `--data`. New characters join the vocabulary automatically.
- **Fine-tune**: use `--init` to start from existing weights; one command, defaults work (verified with `weights-v2.npz`).
- **Scale**: raise `--hidden`, `--layers`, and `--embed`, then retrain.
- **Weight format**: the `.npz` files are numpy archives with these keys:
  - `vocab`: array of characters (shape `(81,)` for v2)
  - `config`: JSON string, e.g. `{"embed_dim": 128, "hidden_dim": 256, "num_layers": 2}`
  - `emb`: embedding matrix `(vocab, embed_dim)`
  - Per layer `i`: `Li_Wz`, `Li_Uz`, `Li_bz`, `Li_Wr`, `Li_Ur`, `Li_br`, `Li_Wn`, `Li_Un`, `Li_bn`
  - `Wo`, `bo`: output projection `(hidden_dim, vocab)` and bias
  - GRU update: `z = sigmoid(x·Wz + h·Uz + bz)`, `r = sigmoid(x·Wr + h·Ur + br)`, `n = tanh(x·Wn + (r∘h)·Un + bn)`, `h' = (1−z)∘n + z∘h`

Contributions, forks, and derivative models are welcome under Apache-2.0.
