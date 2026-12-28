# tiny-english-lm — A Small Open-Weight English Language Model

A small character-level GRU language model with its trained weights published openly. Anyone can extend it and train or fine-tune it on their own text.

**CPU and GPU both supported, with automatic switching.** Training and generation run on CPU (original numpy implementation, no special environment) and on a single NVIDIA GPU (PyTorch/CUDA, FP32). By default (`--device auto`) the code detects whether a CUDA GPU is present and switches automatically: GPU if available, CPU otherwise — the same commands and the same `.npz` weights work on both. See "CPU / GPU support (automatic switching)" below.

- Author: Takeo Yamamoto (GitHub: Takeo140)
- License: Apache-2.0
- Technical report: https://doi.org/10.5281/zenodo.25073798

## Model overview (v2)

- Architecture: character-level GRU (embedding dim 128, hidden dim 256, 2 layers)
- Parameters: 720,849
- Vocabulary: 81 characters (characters appearing in the training data)
- Dependencies: numpy only for the CPU path (Python 3); PyTorch additionally for the GPU (NVIDIA CUDA) path — see `requirements-gpu.txt`
- Weights file: `weights-v2.npz`, about 2.9 MB
- Training corpus: `corpus-v2.txt`, 2,670,557 characters

The original seed model is still included as `weights.npz` (86,271 parameters, embedding dim 64, hidden dim 128, 1 layer, trained on 72,278 characters of the author's own scripts in `corpus.txt`).

An honest note: v2 is about 8 times larger than the seed and trained on about 37 times as much text. It produces more real English words and more sentence-like fragments than the seed, but it is still not coherent English and cannot answer questions. It remains what it was designed to be: an evolvable open-weight seed that anyone can extend, fine-tune, and scale up.

## Design philosophy

Publish a small seed model that anyone can extend, fine-tune, and scale up.

- **Open weights**: the trained weights themselves are published under Apache-2.0. Anyone may use, modify, and redistribute them freely.
- **CPU and GPU, automatically switched**: the numpy CPU implementation reproduces on any machine with no special environment, and the PyTorch version runs the identical model on a single NVIDIA GPU; `--device auto` (the default) picks whichever is available. The code is short enough to read whole and take over.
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

## CPU / GPU support (automatic switching)

This repository supports **both CPU and GPU**, and switches between
them automatically. Training and generation run on CPU with the
original numpy implementation, and on a single NVIDIA GPU via PyTorch
(CUDA, FP32). With the default `--device auto`, the presence of a CUDA
GPU is detected at startup: if one is available it is used, otherwise
the code falls back to CPU — no code or command changes needed, and
the same `.npz` weights are used on both. `--device cpu` forces the
numpy CPU path; `--device cuda` forces the GPU and errors clearly if
none is present.

The GPU implementation lives in `model_torch.py`, `train_torch.py`,
and `device.py`. The torch model
mirrors the numpy model exactly — same GRU equations, same parameter
names, same `.npz` weight format — so `weights.npz` / `weights-v2.npz`
load unchanged, and weights saved from the GPU path load back into the
numpy model. The torch path is FP32 throughout (the v2 weights are
already float32; the original seed weights are float64 and are cast to
FP32 on load). The numpy CPU path is unchanged and still needs only
numpy.

Device selection (`train.py` / `generate.py`):

- `--device auto` (default): CUDA (`cuda:0`) if PyTorch sees an NVIDIA
  GPU, otherwise the original numpy CPU path.
- `--device cuda`: require CUDA; fails with a clear error if no CUDA
  device is available (no silent fallback).
- `--device cpu`: force the original numpy CPU path.

```bash
pip install -r requirements-gpu.txt   # install a CUDA build of PyTorch
python3 train.py --data mytext.txt --init weights-v2.npz --out weights3.npz --device auto
python3 generate.py --weights weights-v2.npz --prompt "The music" --length 200 --device auto
python3 benchmark.py --device auto --batches 32 128 512   # per-batch step time + GPU memory
python3 -m unittest discover -s tests -v                  # incl. CPU/GPU output comparison
```

Notes:

- Training mirrors `train.py`: same batch sampling, Adam, gradient
  clipping at 5.0; saved weights are FP32 `.npz`. Peak GPU memory
  allocated is printed at the end of a CUDA training run.
- `benchmark.py` times full training steps (forward + backward + Adam)
  per batch size with CUDA synchronization, and reports peak GPU
  memory allocated/reserved. `--device cpu` there benchmarks the torch
  CPU path for comparison.
- The CPU/GPU output comparison test (`tests/test_device.py`) checks
  that CPU and GPU logits agree to FP32 tolerance; it is skipped when
  no CUDA device is present. Sampled text for a given `--seed` differs
  between the numpy and PyTorch RNG streams even though the logits
  agree.
- Single-stream generation is sequential and dispatch-bound; a GPU
  mainly helps training at larger batch sizes, and may not speed up
  generation at all.

### Virtual GPU benchmark (estimate, not measured)

No NVIDIA GPU was available in the development environment, so the
following figures are **estimates, not measurements**. They are
derived from the model's arithmetic (≈0.71M multiply-accumulates per
token forward, ≈4.3 MFLOP per token for a full training step) against
an RTX 4060-class GPU (≈15 TFLOPS FP32 peak), discounted heavily for
the small matrices and the 64 sequential timesteps of kernel-launch /
dispatch overhead, plus static memory (weights + gradients + Adam
states ≈ 11.5 MB for v2) and saved activations, with a few hundred MB
allowed for the CUDA context and PyTorch allocator. Run
`benchmark.py` on real hardware for actual numbers.

| Batch (seq 64, v2 model) | Est. ms / training step | Est. tokens/sec | Est. total GPU memory |
|---|---|---|---|
| 32 | 12–25 ms | 80k–170k | 0.4–0.8 GiB |
| 128 | 18–32 ms | 260k–460k | 0.5–1.0 GiB |
| 512 | 25–50 ms | 650k–1.3M | 1.1–1.7 GiB |

Generation (batch 1) is estimated at roughly 300–1,500 characters/sec
on such a GPU — dispatch-bound, possibly no faster than CPU. All
figures in this subsection are estimates only.

## Roadmap

1. **More data**: from the current ~2.7M characters to tens of millions of characters of rights-cleared English text. More data improves generation quality.
2. **Larger dimensions**: retrain with `--hidden 384 --layers 2`, then `--hidden 512 --layers 3`, scaling toward millions of parameters.
3. **GPU port**: done — see "CPU / GPU support (automatic switching)" above. PyTorch/CUDA training and generation carry the existing weights over unchanged.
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

## Proof
Machine-checked invariants of the arithmetic core are in [proof/](proof/README.md). Learning and accuracy are measured, not proved.




## Maintenance Status & Disclaimer

This repository is published **as-is for archival and reference purposes only**. It is not actively maintained and will not receive future updates.

- **Issues & Pull Requests:** Not accepted. Bug reports, feature requests, and PRs will not be reviewed or merged.
- **Provenance & Verification:** Code and documentation in this repository include AI-generated content. Real-world physical behavior and safety constraints have not been verified.
- **Liability:** Provided "AS IS" without warranty of any kind. Use, modify, and redistribute at your own risk. You are free to fork this repository and continue development independently.
- **License:** Apache License 2.0
