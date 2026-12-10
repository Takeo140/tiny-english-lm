# tiny-english-lm — A Small Open-Weight English Language Model

A small character-level GRU language model, implemented with numpy only, with its trained weights (`weights.npz`) published openly. Anyone can extend it and train or fine-tune it on their own text. This is the English companion to [tiny-japanese-lm](https://github.com/Takeo140/tiny-japanese-lm).

- Author: Takeo Yamamoto (GitHub: Takeo140)
- License: Apache-2.0

## Model overview

- Architecture: character-level GRU (embedding dim 64, hidden dim 128, 1 layer)
- Parameters: 86,271
- Vocabulary: 63 characters (characters appearing in the training data)
- Dependencies: numpy only (Python 3)
- Weights file: `weights.npz`, about 0.7 MB

An honest note: the current weights are a small seed model trained on about 72,000 characters. Generated text sounds English-like but is not yet coherent. This is not merely a toy, however — it is the starting point of an evolvable open-weight AI model, built on the design philosophy below.

## Design philosophy

Publish a small seed model that anyone can extend, fine-tune, and scale up.

- **Open weights**: the trained weights themselves are published under Apache-2.0. Anyone may use, modify, and redistribute them freely.
- **numpy only**: training and generation reproduce on any machine, with no special environment. The code is short enough to read whole and take over.
- **Dimensions separated as config**: hidden size, layer count, and embedding size are configuration, so the model can be enlarged and retrained.
- **Fine-tuning is the intended use**: start from the published weights and fine-tune on your own text; new characters are added to the vocabulary automatically. Growing the seed is the expected way to use it.
- **Documented format**: the architecture and weight format are documented so others can pick up development.

## Roadmap

1. **More data**: from the current ~72k characters to hundreds of thousands or millions of characters of rights-cleared English text, such as public-domain works. More data improves generation quality.
2. **Larger dimensions**: retrain with `--hidden 256 --layers 2`, then `--hidden 512 --layers 3`, scaling from tens of thousands to millions of parameters.
3. **GPU port**: numpy training is slow; port to PyTorch or similar for GPU training. The weight format is documented, so existing weights can be carried over.
4. **Tokenizer evolution**: from character-level to subword (BPE etc.) for better vocabulary efficiency and longer context.
5. **Architecture evolution**: from GRU to Transformer with longer context. The config and documented weight format carry over.

Each step can be done independently. Partial contributions — adding data only, scaling only, porting only — are welcome.

## Training data

The model was trained on the author's own English podcast and radio scripts (72,278 characters total), included as `corpus.txt`. Speaker labels were removed. No external scraping was used.

- `great-lives/ep1`–`ep5/script.txt` (Great Lives, English biography series)
- `human-rights-udhr/ep1`–`ep4/script.txt` (The Universal Declaration — Article by Article)
- `old-american-music/ep1`–`ep6/script-seg*.txt` (Old American Music)
- `world-music/ep1`–`ep5/script.txt` (Yamamoto World Music)
- `podcasts/yamamoto-classical-radio-*/script.txt` and `podcasts/yamamoto-radio-en-*/script.txt` (Yamamoto Classical Radio)

Training: 120 epochs total on CPU (50 epochs, then 70 more as fine-tuning), final loss 0.99.

## Usage

Generate:

```bash
python3 generate.py --prompt "The music" --length 200
python3 generate.py --prompt "Hello, and welcome" --length 200 --temperature 0.7 --seed 1
```

Train from scratch on your own text:

```bash
python3 train.py --data mytext.txt --out weights.npz
```

Fine-tune from the published weights:

```bash
python3 train.py --data mytext.txt --init weights.npz --out weights2.npz
```

Scale up:

```bash
python3 train.py --data bigtext.txt --hidden 256 --layers 2 --embed 128 --out weights_big.npz
```

## Extending this model

- **Add data**: put your text in a UTF-8 file and pass it to `--data`. New characters join the vocabulary automatically (verified: fine-tuning on text containing a new character grows the vocabulary and generation reflects it).
- **Fine-tune**: use `--init` to start from existing weights; one command, defaults work.
- **Scale**: raise `--hidden`, `--layers`, and `--embed`, then retrain.
- **Weight format**: `weights.npz` is a numpy archive with these keys:
  - `vocab`: array of characters (shape `(63,)`)
  - `config`: JSON string, e.g. `{"embed_dim": 64, "hidden_dim": 128, "num_layers": 1}`
  - `emb`: embedding matrix `(vocab, embed_dim)`
  - Per layer `i`: `Li_Wz`, `Li_Uz`, `Li_bz`, `Li_Wr`, `Li_Ur`, `Li_br`, `Li_Wn`, `Li_Un`, `Li_bn`
  - `Wo`, `bo`: output projection `(hidden_dim, vocab)` and bias
  - GRU update: `z = sigmoid(x·Wz + h·Uz + bz)`, `r = sigmoid(x·Wr + h·Ur + br)`, `n = tanh(x·Wn + (r∘h)·Un + bn)`, `h' = (1−z)∘n + z∘h`

Contributions, forks, and derivative models are welcome under Apache-2.0.
