# Datasets and preprocessing

[Model overview](../README.md) · [Source URLs and checksums](../benchmarks/sources.json) · [Preparation code](../benchmarks/prepare.py) · [Dataset loaders](../benchmarks/datasets.py)

The project supports five image generation tasks and five language generation tasks. It also provides plain TinyStories language modeling, synthetic rule following, four NeuroGym task suites, Permuted MNIST, and an optional Meta-World MT10 environment. Data and evaluation weights are obtained from their respective providers. Consult each provider's terms before using or redistributing them.

## Preparing the generation datasets

Run these commands from the repository root in an activated Python environment. The preparation command downloads and processes data without starting training.

```bash
python -m pip install -e '.[generation,generation-eval]'
python -m benchmarks.prepare all --data data
```

To prepare only selected datasets, supply their names in place of `all`. The synthetic task, MNIST, and online environments have separate instructions below.

```bash
python -m benchmarks.prepare svhn story_rules --data data
python -m benchmarks.train svhn --data data --seed 0 --out runs/svhn
python -m benchmarks.train story_rules --data data --seed 0 --out runs/story_rules
```

### Files, integrity, and offline use

The `--data` argument points to the common data root. Use the same prepared data for training and evaluation.

- **Raw files.** The [source manifest](../benchmarks/sources.json) lists each download URL, local filename, and expected SHA-256 digest. The preparation command checks each file before parsing it. TinyStories uses a bounded stream and checks the three selected text splits instead.
- **Prepared files.** Each dataset directory contains `manifest.json` with split information and hashes of the model inputs. The loader verifies those hashes. Running preparation again validates an existing dataset. To rebuild while keeping the previous copy, use another data root.
- **Offline preparation.** Place the source files under `data/<name>/raw/` using the filenames in the manifest. For example, use `data/wikitext2/raw/train.parquet` and `data/cornell/raw/cornell.zip`. The TinyStories filenames are listed below. Alternatively, transfer the entire prepared directory, including its manifest.
- **Mirrors.** Set `HF_ENDPOINT` to a trusted Hugging Face endpoint, `CIFAR10_URL` or `CIFAR100_URL` to the full archive URL, or `SVHN_BASE_URL` to a directory containing the two MAT files. The same checksums apply. Rerun the command after an interrupted download to reuse verified files.

## Image generation

| Dataset key | Source and raw files | Train / validation / test images | Classes |
|---|---|---:|---:|
| `cifar10` | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), `cifar-10-python.tar.gz` | 45,000 / 5,000 / 10,000 | 10 |
| `svhn` | [SVHN](https://ufldl.stanford.edu/housenumbers/), `train_32x32.mat` and `test_32x32.mat` | 65,937 / 7,320 / 26,032 | 10 |
| `cifar100` | [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html), `cifar-100-python.tar.gz` | 45,000 / 5,000 / 10,000 | 100 |
| `fashion_mnist` | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist/tree/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion), four compressed IDX files | 55,000 / 5,000 / 10,000 | 10 |
| `kmnist` | [Kuzushiji-MNIST](https://codh.rois.ac.jp/kmnist/), four compressed IDX files | 55,000 / 5,000 / 10,000 | 10 |

### Splits and pixel values

Keep the official test split intact. Visit class labels in ascending order and shuffle each class's training indices with one NumPy generator seeded with 1729. Reserve 500 images per class for CIFAR-10, Fashion-MNIST, and KMNIST, and 50 per class for CIFAR-100. For SVHN, reserve 10% of each class rounded down. Use the cropped single-digit train and test files, omit the extra split, and use torchvision's mapping to digits 0–9. Save sorted training and validation indices independently of the model seed.

CIFAR and SVHN retain their original $32\times32$ RGB pixels. Pad each $28\times28$ grayscale image with two zero-valued pixels on every side before normalization. CIFAR-10 uses the extracted torchvision files and saved indices. The other datasets store `<split>.npy` and `<split>_labels.npy`. The loader converts pixels to channel-first floating-point tensors in $[-1,1]$ using $p/127.5-1$. There is no random cropping, flipping, or color augmentation.

### Diffusion target

For each image, draw a diffusion timestep uniformly from a 100-step cosine schedule and draw independent Gaussian noise $\epsilon$. Given the noisy image, timestep, and class, predict $\epsilon$ using mean squared error over pixels and channels. The DCN model uses [`PatchNoisePrior`](../src/dcn/diffusion.py) for patch whitening and residual decoding. It uses fixed spatial and channel correlations, with a single-channel covariance for grayscale data. No dataset statistics are fitted. The SwiGLU and Spline KAN baselines project the noisy patches directly and predict the full noise tensor. All three models retain the class and time tokens and adaptive layer normalization.

### Image quality metrics

```bash
python -m benchmarks.quality runs/svhn --data data
```

The evaluator restores the architecture and weights from `best.pt` and verifies the prepared data against the training record. On first use, TorchMetrics and torch-fidelity obtain the Inception-v3 feature weights. For offline evaluation, place `weights-inception-2015-12-05-6726825d.pth` under the `checkpoints/` subdirectory of `torch.hub.get_dir()`. The [evaluator](../benchmarks/quality.py) contains the expected SHA-256 digest.

- **MSE** uses the complete test split. Validation and test noise use seeds 9001 and 9002, respectively.
- **FID and KID** use the same 1,000 generated images and 1,000 reference images. The reference set draws an equal number per class from the official test split with seed 1729. Generated labels cycle through classes. Sampling uses seed 8042, batches of 20, and 100 ancestral DDPM steps with a clipped clean-image estimate, no guidance, and no exponential moving average.
- **Features** are 2,048-dimensional Inception activations. The evaluator quantizes samples to uint8 and repeats grayscale values across three channels. FID uses all features. KID reports the mean and standard deviation across 20 subsets of 100 samples. Keep the feature extractor and sample counts fixed when comparing scores.

## Language generation

| Dataset key | Source | Train / validation / test examples | Scored tokens |
|---|---|---:|---|
| `story_rules` | Derived from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) | 48,762 / 2,180 / 2,158 | Continuation or missing span, including EOS |
| `wikitext2` | [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) | 12,369 / 1,289 / 1,469 | Next tokens within each article |
| `shakespeare` | [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt) | 1,064 / 142 / 157 | Next tokens within each split |
| `e2e` | [Cleaned E2E](https://github.com/tuetschek/e2e-cleaning/tree/164acdf986146d76f18893b3de9488725deda4c2/cleaned-data) | 33,525 / 4,299 / 4,693 | Restaurant description and EOS |
| `cornell` | [Cornell Movie-Dialogs](https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html) | 179,771 / 21,906 / 19,383 | Next reply and EOS |
| `tinystories` | Plain language modeling on the StoryRules source corpus | 24,691 / 1,112 / 1,087 | Next tokens within each story |

### Tokenization and loss masks

Train a separate byte-level BPE tokenizer on the training split of each source corpus. Use a target vocabulary of 4,096 entries, the full byte alphabet, and no automatic prefix space. PAD, EOS, and UNK have IDs 0, 1, and 2. For conditional tasks, supply each training prompt and response as separate texts. The prepared files include `tokenizer.json`, JSONL records, and NumPy arrays. StoryRules shares the TinyStories tokenizer and adds four model-side control IDs.

For plain text, enclose each document in EOS tokens and extract windows of 257 tokens with stride 256. Pad the tail with zeros. The first 256 positions form the input and the last 256 form the target. Windows share one boundary token and never cross documents.

E2E and Cornell store `<split>.npy` and `<split>_targets.npy`. StoryRules constructs its pairs at load time. In all three tasks, the response delimiter predicts the first response token. Prompt and padding targets are zero. Cross-entropy is the summed loss divided by the number of nonzero targets. Perplexity is the exponential of this average. Compare perplexities only under the same tokenizer and scoring mask.

### TinyStories and StoryRules

Use revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. For offline preparation, put `TinyStories-train.txt` and `TinyStories-valid.txt` under `data/tinystories/raw/`. The online reader stops when it has enough stories. Split on lines containing only `<|endoftext|>`, strip surrounding whitespace, and deduplicate across splits by the SHA-256 digest of each complete story.

Take the first 20,000 unique training stories in source order. Take the first 2,000 previously unseen stories from the official validation file. Use the first 1,000 for validation and the remaining 1,000 for testing. This defines a bounded subset of the corpus.

`story_rules` reads `data/tinystories`. Remove PAD and EOS from each chunk, retain chunks with at least eight content tokens, and take at most the first 251 tokens. Divide these into four consecutive equal-length spans $A,B,C,D$, dropping the remainder. Each chunk yields two examples.

| Instruction | Visible prompt | Target |
|---|---|---|
| Continue | `EOS CONTINUE A GAP C RESPONSE` | `D EOS` |
| Infill | `EOS INFILL A GAP C RESPONSE` | `B EOS` |

CONTINUE, INFILL, RESPONSE, and GAP occupy the four IDs immediately following the base vocabulary, giving the model 4,100 entries. The instruction is visible to causal attention. During teacher forcing, the answer is shifted by one position. Neither the current target nor a future token is supplied as a separate context signal.

### WikiText-2 and Shakespeare

- **WikiText-2** uses the official train, validation, and test Parquet files of `wikitext-2-raw-v1`. Read the `text` column with PyArrow. Split articles at top-level headings such as `= Article =`, preserving the original lines within each article.
- **Shakespeare** reads `input.txt` as UTF-8 and splits it contiguously at 80% and 90% of its character count, rounded down. Split before tokenization and windowing.

### E2E and Cornell

- **E2E** uses `train-fixed.no-ol.csv`, `devel-fixed.no-ol.csv`, and `test-fixed.csv`. The `mr` field supplies a structured prompt and `ref` supplies its verbalization. Check that meaning representations are disjoint across splits. Keep every reference. The pinned source fits a context length of 256. The preparation code can raise the shared length to 512 and rejects longer inputs.
- **Cornell** reads `movie_lines.txt` and `movie_conversations.txt` from the ZIP using ISO-8859-1. Check speaker and movie identifiers. Sort movie IDs, shuffle them with NumPy seed 1729, and split at 80% and 90% so each movie occurs in only one split. Mark the two speakers as A and B. Use the preceding turns and the next speaker's tag as a prompt, keeping its most recent 128 tokens. Drop examples if the complete reply plus EOS cannot fit. The local manifest lists dropped IDs.

Both tasks encode `EOS prompt <response> answer EOS`, with a reserved `<response>` token in the vocabulary.

### Synthetic rule following

`python -m benchmarks.train rule_bridge` builds examples in memory using [`rules.py`](../benchmarks/rules.py). Data seed 20261023 generates disjoint sets of 2,048 training, 256 validation, and 512 test sequences over 16 symbols. Each sequence has length 8–16 and appears under three instructions that copy, reverse, or increment each symbol cyclically. A visible instruction ID selects the rule. The model scores the response and EOS within a 64-token context. The generator also defines 256 longer sequences of length 20–24 in `longer_test`. Default evaluation uses the regular test split.

## NeuroGym cognitive tasks

[NeuroGym](https://github.com/neurogym/neurogym) generates trials online from a seed and task specification. No dataset download is needed. Run any of the following configurations.

```bash
python -m pip install -e '.[cognitive,dev]'
python -m benchmarks.cognitive --config configs/context.json
python -m benchmarks.cognitive --config configs/go_anti.json
python -m benchmarks.cognitive --config configs/matching.json
python -m benchmarks.cognitive --config configs/yang19.json
```

| Configuration | Environment | Somatic input | Dendritic context |
|---|---|---|---|
| `context` | ContextDecisionMaking | Five observed features after removing explicit cues | Two observed context cues |
| `go_anti` | go, anti, dlygo, dlyanti | 33 observed features | Four-way task ID |
| `matching` | dms, dnms | 33 observed features | Two-way task ID |
| `yang19` | All 20 Yang19 tasks | 33 observed features | Twenty-way task ID |

The [task definitions](../benchmarks/cognitive.py) enumerate the overlapping suites. One-hot task IDs are available throughout a trial by default. Use `--cue initial` to supply the cue only at the first step. Observations use 100 ms bins. Pad trials within each batch and keep separate valid-position and decision-period masks. Decision and pre-decision positions each receive half the total loss weight. The first nonzero decision response commits the choice. A no-go response must withhold action throughout the decision period.

The training source uses the model seed with an offset of 101 per subenvironment. Validation and test sources add 100,000 and 900,000 to the seed. Evaluation uses 500 test trials per task. The `parameter_budget` setting selects equal hidden widths. Configurations with validation stopping support a second stage using `--refine-from <checkpoint> --lr 0.0005`, restoring the selected weights and optimizer state and drawing fresh training trials.

## Permuted MNIST

[torchvision MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) downloads the digit images and labels into `data/MNIST/raw/` on first use. For offline use, copy a prepared `MNIST/` directory into the specified data root.

```bash
python -m pip install -e '.[mnist]'
python -m benchmarks.permuted_mnist --config configs/permuted_mnist.json --data data
```

Flatten each of the 60,000 training and 10,000 test images to 784 values and divide pixels by 255. The first of ten tasks preserves pixel order. Draw the other nine permutations with `torch.randperm` using the training seed. Each task uses the same permutation for training and testing and supplies a ten-way one-hot ID. The default configuration trains for one epoch per task without replay. Reset the state for each image, present the entire image four times, and classify from the last step with one shared head. Evaluate all tasks seen so far after each task.

For validation, `--validation-images N` reserves N training examples with seed 271828 and trains on the rest. This mode leaves the official test set untouched. See the [Permuted MNIST loader](../benchmarks/permuted_mnist.py).

## Meta-World MT10

[Meta-World](https://github.com/Farama-Foundation/Metaworld) generates trajectories online in MuJoCo. Install the robotics extra in a separate environment because its Gymnasium requirement differs from NeuroGym's.

```bash
python -m venv .venv-robotics
.venv-robotics/bin/python -m pip install -e '.[robotics]'
```

The [MT10 adapter](../benchmarks/metaworld_mt10.py) and [configuration](../configs/metaworld_mt10.json) create ten task environments, sampling goals within each task family with a 500-step episode limit. Append the ten-way task ID to the observation. The feature extractor routes the observation and task ID to the soma and dendrite of a static DCN, followed by a shared PPO policy. Evaluation samples new goals from the same ten families, with seed offsets of 100,000 for the environment and 200,000 for evaluation. This optional environment is separate from data preparation and the default test suite.
