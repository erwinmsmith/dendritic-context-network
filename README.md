# Dendritic Context Network

A Dendritic Context Network (DCN) gives each neuron two inputs. The **soma** receives a content signal $x$. The **dendrite** receives a context signal $c$ that changes how the neuron responds to that content. For example, a direction cue can call for opposite actions under the *go* and *anti* rules. The same sensory input can support both decisions if the rule changes the gain of the sensory response.

This PyTorch implementation includes a two-compartment neuron, a recurrent network, and a shared feed-forward module for two Transformer architectures. A class-conditional diffusion Transformer (DiT) uses attention and neighboring patches as context. A decoder-only language model mixes causal attention with the local residual stream.

[Data preparation](docs/datasets.md) · [Neuron implementation](src/dcn/model.py) · [Transformer blocks](src/dcn/transformer.py) · [Diffusion and sampling](src/dcn/diffusion.py) · [Fused inference](#fused-inference) · [Training](benchmarks/train.py)

## Quick start

Use Python 3.11 or 3.12. From the repository root, install the package and run a small, self-contained sequence task.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[generation,generation-eval,dev]'
python -m benchmarks.train rule_bridge --device cpu --steps 2 --eval-batches 1
python -m pytest -q
```

For the model API alone, install with `python -m pip install -e .`. The [dataset guide](docs/datasets.md) covers optional dependencies, download sources, offline preparation, splits, tokenization, and evaluation.

## The DCN neuron

Each compartment projects its own input. In the base neuron, both projections use a hyperbolic tangent.

$$
u_t=\tanh(W_s x_t+b_s),\qquad v_t=\tanh(W_d c_t+b_d)
$$

The recurrent neuron maintains a somatic state $s_t$ and a dendritic state $d_t$. The two update rates are learned independently for every neuron.

$$
\begin{aligned}
s_t &= (1-\lambda_s)\odot s_{t-1}+\lambda_s\odot u_t,\\
d_t &= (1-\lambda_d)\odot d_{t-1}+\lambda_d\odot v_t.
\end{aligned}
$$

Each rate is the sigmoid of a trainable logit. A higher rate gives more weight to the current input. The base recurrent network initializes $\lambda_s=0.5$ and $\lambda_d=0.2$. The dendritic state controls both the gain and the offset of the somatic response.

$$
h_t=\tanh\big((\alpha+\gamma\odot d_t)\odot s_t+\beta\odot d_t+b\big)
$$

`DCN` uses the instantaneous values $s=u$ and $d=v$. `DCNSequence` applies the recurrence over a time-major tensor and returns the final state of every layer. Each layer receives the same explicit context in these two APIs.

```python
import torch
from dcn import DCN, DCNSequence

static = DCN(5, 2, [64, 64], 3)
logits = static(torch.randn(8, 5), torch.randn(8, 2))  # [8, 3]

recurrent = DCNSequence(5, 2, [64, 64], 3)
x, c = torch.randn(20, 8, 5), torch.randn(20, 8, 2)
logits, state = recurrent(x, c)  # [time, batch, 3]
```

### The Transformer feed-forward module

Both Transformer adapters use `DCNFeedForward`. It retains the two state updates above and changes the candidate activations and the readout. The somatic projection is linear. The dendritic projection uses SiLU. The **current candidate** $v_t$ modulates the somatic state immediately, while the **accumulated state** $d_t$ contributes a slower additive signal.

$$
\begin{aligned}
u_t &= W_s x_t+b_s,\qquad v_t=\mathrm{SiLU}(W_d c_t+b_d),\\
z_t &= \alpha\odot s_t+\beta\odot d_t+\gamma\odot s_t\odot v_t+b,\\
y_t &= W_o z_t+b_o.
\end{aligned}
$$

The output projection acts directly on $z_t$ without an outer tanh. The initial values are $\lambda_s=0.9$, $\lambda_d=0.2$, $\alpha=\beta=b=0$, and $\gamma=1$. All are trainable. Each block starts its own scan from zero on every forward pass. A parallel prefix scan computes the recurrence along the token dimension.

```python
import torch
from dcn import DCNFeedForward

ffn = DCNFeedForward(width=128, hidden=512)
x = torch.randn(2, 64, 128)
c = torch.randn_like(x)
y = ffn(x, c)  # [batch, tokens, width]
```

Use this interface when two aligned input streams are available. The full adapters below construct a different input mixture for each group or neuron. They combine mixing with the existing projection matrices and call `from_projections`, avoiding a separate input tensor for every neuron.

## Integrating DCN into a Transformer

Both reference models use four blocks, a model width of 128, four attention heads, and 512 DCN neurons per block. Let $H$ be the residual stream entering a block and $A$ the output of its attention projection, before the residual addition. Each block constructs its own $x$ and $c$.

| Component | Image DiT | Decoder-only language model |
|---|---|---|
| Attention | Bidirectional over two condition tokens and 64 patches | Causal over the visible prefix |
| Somatic source | Conditioned attention residual | Local representation plus group-scaled attention |
| Dendritic source | Attention or one of four neighboring patches | Attention plus a rate-dependent fraction of the local representation |
| Scan order | Time token, class token, then patches in row-major order | Left to right over tokens |
| Prediction | Noise at each pixel and channel | Next-token logits |

### Diffusion Transformer

[`TinyDiffusionTransformer`](src/dcn/diffusion.py) takes a noisy $32\times32$ image, a diffusion timestep $\tau$, and a class label. A fixed Gaussian patch prior whitens each $4\times4$ patch. The model embeds the patches, adds learned positions, and prepends time and class tokens. Their summed embedding drives the shift, scale, and gates in each adaLN-Zero block.

1. Form the gated residual $R=H+g_1\odot A$ and the conditioned input $X=(1+a_2)\odot\mathrm{LN}(R)+b_2$.
2. Assign a context $C$ to each neuron. Half use normalized attention. The other half split evenly across the north, south, west, and east neighbors of $X$. The grid replicates border values. Both condition positions always use attention.
3. Split $X$ and $C$ into channel halves. Rotate each pair using learned angles $p,q$ and a fixed sign pattern $\sigma_i$ for neuron $i$. These elementwise rotations let each compartment read both sources.

$$
\begin{aligned}
x_i &= [X_0\cos p+\sigma_i C_1\sin p,\ X_1\cos q-\sigma_i C_0\sin q],\\
c_i &= [C_0\cos q+\sigma_i X_1\sin q,\ C_1\cos p-\sigma_i X_0\sin p].
\end{aligned}
$$

The block returns $R+g_2\odot y$. After the last block, the model discards the two condition positions and combines the decoded neural residual with the prior's noise estimate. The DCN index $t$ advances through positions **within one denoising call**. The diffusion timestep $\tau$ selects the noise level.

### Decoder-only language model

[`TinyLanguageModel`](src/dcn/transformer.py) illustrates the LLM integration in a small causal decoder. Each block computes $A=\mathrm{CausalAttention}(\mathrm{LN}_1(H))$. For neuron $i$, let $g$ denote its somatic group and $r$ its dendritic group.

The dendritic update rate interpolates between two learned mixing coefficients.

$$
\mu_i=(1-\lambda_{d,i})\mu_{r,\mathrm{slow}}+\lambda_{d,i}\mu_{r,\mathrm{fast}}.
$$

The soma uses the block's second layer normalization. The dendrite uses layer normalization without an affine transformation.

$$
x_i=\mathrm{LN} _2(H+\eta_g A),\qquad c_i=\mathrm{LN} _{\mathrm{no\ affine}}(A+\mu_i H).
$$

The 64 somatic coefficients start at one. Both endpoints of each of the 32 dendritic groups start at zero. Initially the soma reads the normalized attention residual and the dendrite reads normalized attention. As the endpoints are learned, the same rate that governs dendritic memory also controls the contribution of local information.

The block returns $H+A+y$. The input embedding and output projection share weights. During training, the model applies dropout with probability 0.2 to embedding elements before adding positional embeddings.

### Using the blocks

```python
import torch
from dcn import TransformerBlock, TinyDiffusionTransformer, TinyLanguageModel

text_block = TransformerBlock(causal=True)
text_out = text_block(torch.randn(2, 32, 128))

image_block = TransformerBlock(causal=False)
image_out = image_block(torch.randn(2, 66, 128), context=torch.randn(2, 128))

dit = TinyDiffusionTransformer(channels=3, classes=10)
eps = dit(torch.randn(2, 3, 32, 32), torch.tensor([4, 30]), torch.tensor([1, 8]))
lm = TinyLanguageModel(vocab_size=4100).eval()
logits = lm(torch.randint(0, 4100, (2, 32)))
```

To adapt an existing backbone, keep its attention and residual paths. Use `TransformerBlock.text_ffn` or `TransformerBlock.image_ffn` as the integration point and pass the attention output before residual addition. The text adapter also needs the incoming residual $H$. The image adapter needs the conditioned residual $X$ and the two leading condition positions.

- The number of heads must divide the model width. The text hidden size must be a multiple of 64.
- The image model width must be a power of two of at least 2. The hidden size must be divisible by both the width and 8. The patch grid must be square.
- A regular language model call processes the entire prefix. Use `TokenCache` below to reuse the attention keys and values and both compartment states.

## Fused inference

[`optimize`](src/dcn/inference.py) creates a frozen evaluation copy of a trained `TinyLanguageModel` or `TinyDiffusionTransformer`. Load the original checkpoint first, move the model to the target device and convert it once. The original model stays available for training. Both compartment states and the instantaneous gain are preserved. Fusion targets latency by reducing GPU kernel launches and intermediate tensor writes. Peak memory can increase, particularly if both copies stay on the GPU.

| Backend | Use | Execution |
|---|---|---|
| `packed` (default) | Full text, cached text or image denoising | PyTorch on CPU or CUDA. Precompute input mixing coefficients and pack the two projections. |
| `scan` | Full text or a single DiT denoising call | CUDA. Run the packed projections, then fuse SiLU, both parallel scans and the gain in one kernel per block. |
| `decode` | One new token per sequence with `TokenCache` | CUDA. Prefill in PyTorch, then fuse input mixing, normalization, both projections, state updates and gain in one kernel per block. |

Use FP32 with autocast disabled. The [Triton kernels](src/dcn/_triton.py) target the reference width of 128 and hidden size of 512. The scan kernel accepts 1–256 positions, including the DiT's 66 positions. Attention and the output projection run separately. The first call for a new kernel shape includes compilation time.

For `packed`, the base install is sufficient. For CUDA, install a compatible CUDA build of PyTorch on Linux, then run the following from the repository root. The kernels were tested on an RTX 4090 D with PyTorch 2.12.1+cu130 and Triton 3.7.1.

```bash
python -m pip install -e '.[inference,dev]'
python -m pytest -q tests/test_inference.py
```

### Decode a prompt and reuse the cache

This example uses random weights and token IDs to check equivalence. For a trained model, construct it with the training vocabulary size and context length, then call `lm.load_state_dict(torch.load("runs/story_rules/best.pt", map_location="cpu", weights_only=True)["model"])` before conversion.

```python
import torch
from dcn import TinyLanguageModel
from dcn.inference import TokenCache, optimize

device = "cuda" if torch.cuda.is_available() else "cpu"
lm = TinyLanguageModel(vocab_size=4100).eval().to(device)
decoder = optimize(lm, "decode" if device == "cuda" else "packed")
cache = TokenCache(decoder)
prompt = torch.randint(1, 4100, (2, 16), device=device)

with torch.inference_mode():
    logits = cache(prompt)                      # [batch, 1, vocab_size]
    token = logits.argmax(dim=-1)               # [batch, 1]
    logits = cache(token)                       # only the new token
    reference = lm(torch.cat((prompt, token), dim=1))[:, -1:]
    torch.testing.assert_close(logits, reference, atol=3e-4, rtol=1e-4)
cache.clear()
```

Use one cache per independent batch of equal-length, unpadded prompts. After the first call, pass exactly one token per sequence in the same batch order. The prefix and all appended tokens must fit the model's context length. Call `clear()` before starting a new batch. Calling `decoder(tokens)` directly recomputes the full prefix and bypasses the incremental kernel.

### Score a full sequence or denoise an image

```python
import torch
from dcn import TinyDiffusionTransformer, TinyLanguageModel
from dcn.inference import optimize

device = "cuda" if torch.cuda.is_available() else "cpu"
backend = "scan" if device == "cuda" else "packed"
lm = optimize(TinyLanguageModel(vocab_size=4100).to(device), backend)
dit = optimize(TinyDiffusionTransformer().to(device), backend)

with torch.inference_mode():
    logits = lm(torch.randint(1, 4100, (2, 256), device=device))
    noisy = torch.randn(2, 3, 32, 32, device=device)
    eps = dit(noisy, torch.tensor([4, 30], device=device), torch.tensor([1, 8], device=device))
```

The converted DiT also works with `sample_images`. Its two states reset at each denoising call. For deployment, retain just the converted model and rebuild it whenever the training weights change.

## Training and evaluation

```bash
python -m benchmarks.prepare cifar10 svhn story_rules shakespeare --data data
python -m benchmarks.train cifar10 --seed 0 --out runs/cifar10
python -m benchmarks.quality runs/cifar10
python -m benchmarks.train story_rules --seed 0 --out runs/story_rules
```

Choose a fresh output directory for each run. The trainer uses CUDA when available. The default optimizer is AdamW with a batch size of 16, a 100-step warmup, a peak learning rate of $3\times10^{-4}$, weight decay of 0.01, and a gradient norm limit of 1.

| Protocol | Image | Language |
|---|---|---|
| Validation objective | Noise MSE | Token cross-entropy |
| Validation interval | 1,000 steps | 500 steps |
| Earliest start of stopping patience | 20,000 steps | 10,000 steps |
| Test metrics | MSE, FID, KID | Cross-entropy, perplexity |

The learning rate halves on a validation plateau. Once it reaches $3\times10^{-6}$ and the minimum step count has elapsed, training stops after 12 validation checks without a relative improvement greater than 0.1%. By default there is no fixed step cap. Use `--steps` to impose a cap and `--eval-batches` only for short execution checks.

The trainer restores the checkpoint with the lowest validation loss from `best.pt` and writes test metrics to `summary.json`. For images, `benchmarks.quality` separately computes FID and KID and saves a sample grid. The [dataset guide](docs/datasets.md) specifies the reference samples, feature extractor, and sampling procedure.

### Single-input Transformer baselines

Use `--model swiglu` or `--model spline-kan` with the same trainer. The default is `dcn`. The following examples run one seed. For the six-seed comparison, run seeds 0 through 5 in separate directories for each model and dataset.

```bash
python -m benchmarks.train story_rules --model swiglu --seed 0 --out runs/story_rules-swiglu-s0
python -m benchmarks.train cifar10 --model spline-kan --seed 0 --out runs/cifar10-spline-kan-s0
python -m benchmarks.quality runs/cifar10-spline-kan-s0
```

In every block both baselines receive a single tensor $X$. In the language model, $X$ is the normalized post-attention residual. In the DiT, $X$ also includes the usual adaptive normalization from class and time. The attention output enters the FFN only through the residual. Both baselines use ordinary patch embeddings for images and zero embedding dropout for language.

| FFN | Width | Computation |
|---|---:|---|
| [SwiGLU](benchmarks/neuron_baselines.py) | 523 | Two bias-free projections of the same $X$, a SiLU gate, elementwise multiplication and a bias-free output projection |
| [Spline KAN](benchmarks/standard_kan.py) | 87 | Two spline layers, $128 \to 87 \to 128$, with a SiLU term and eight cubic B-spline coefficients per edge |

Spline KAN starts with five uniform intervals. Every 200 steps through step 2,000, it updates each grid from the current training batch using 98% empirical quantiles and 2% uniform spacing. A least-squares change of basis refits the spline coefficients and resets their optimizer moments. Evaluation and sampling use the knots saved in the checkpoint. CUDA uses the Triton implementation when available. CPU uses the PyTorch recurrence.

For cached text generation, pass the restored single-input model in evaluation mode directly to `TokenCache`. Only the attention keys and values need caching. The `optimize` conversion above is specific to DCN.

The cognitive and permuted-MNIST benchmarks have a different input protocol. Their visible task cue is part of the initial observation. These sequence models retain that cue at the input and use the fixed-grid spline control in the cognitive comparisons.
