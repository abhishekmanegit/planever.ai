# AbhiAI Architecture and Mathematics

This document explains every major component of the from-scratch GPT-style
model in this repository: what it does, why it is needed, the mathematics,
and where the implementation lives.

Notation used throughout:

| Symbol | Meaning |
| --- | --- |
| `B` | batch size |
| `T` | sequence length (time / context) |
| `C` | embedding width (`n_embd`) |
| `H` | number of attention heads (`n_head`) |
| `d_k` | head width, `d_k = C / H` |
| `V` | vocabulary size |
| `L` | number of Transformer layers (`n_layer`) |
| `x` | hidden states, shape `(B, T, C)` |
| `W` | a learned weight matrix |

---

## 1. End-to-end data flow

```text
raw text
   |
   v
byte-level BPE tokenizer          model/tokenizer.py
   |
   v
token ids (B, T)
   |
   v
token embedding + position embedding      model/embeddings.py
   |
   v
+--------------------------------------+
| L x Transformer decoder block        |  model/transformer_block.py
|   LayerNorm -> causal attention -> + |
|   LayerNorm -> MLP -> +              |
+--------------------------------------+
   |
   v
final LayerNorm
   |
   v
LM head (linear projection to vocab)
   |
   v
logits (B, T, V)
   |
   +--> training: cross-entropy against token t+1
   |
   +--> generation: sample token t+1, append, repeat
```

---

## 2. Tokenization

**What it does.** Converts text into integers from a finite vocabulary.

**Why it is needed.** Neural networks operate on numbers, not strings. A
tokenizer defines the mapping between text and the model's input/output space.

**How it works here.** `model/tokenizer.py` implements byte-level BPE:

1. Normalize the text and split it into word/punctuation chunks with a GPT-2
   style regular expression.
2. Convert each chunk to UTF-8 bytes: `b = [b_0, b_1, ..., b_m]`.
3. Count adjacent byte pairs across the corpus, weighted by word frequency.
4. Merge the most frequent pair into a new token id.
5. Repeat until the target vocabulary size is reached.

Token id layout:

```text
0 .. 255                 raw UTF-8 bytes
256 .. 256+S-1           special tokens (<pad>, <unk>, <bos>, <eos>,
                         <|user|>, <|assistant|>, <|end|>)
256+S .. V-1             learned BPE merged tokens
```

Because every string is representable as bytes, there is no true unknown
character. Unknown-token handling still exists for malformed ids.

**Merge objective.** For a corpus of word types `w` with frequency `f(w)`,
the pair count is:

```text
count(a, b) = sum over words w containing adjacent pair (a, b) of f(w)
```

We merge the pair with the largest count. The implementation updates only the
word types that contain the chosen pair, which keeps training fast.

**Code:** `model/tokenizer.py` (`BPETokenizer.train`, `_encode_piece`,
`encode`, `decode`, `apply_chat_template`).

---

## 3. Embeddings

**What it does.** Maps each token id to a dense vector and adds a vector that
encodes its position.

**Why it is needed.** A Transformer's attention is permutation-invariant: it
has no inherent sense of order. Positional information must be injected
explicitly.

For token id `t_i` at position `i`:

```text
x_i = E_token[t_i] + E_position[i]
```

Shapes:

```text
E_token:    (V, C)
E_position: (T_max, C)
x:          (B, T, C)
```

**Code:** `model/gpt.py` (the embeddings are added in `GPT.forward`), with a
standalone educational implementation in `model/embeddings.py`
(`GPTEmbeddings`). In the current implementation the position embedding is
learned, not sinusoidal. Both are valid; learned positions are simple and
work well for short contexts.

---

## 4. Causal multi-head self-attention

This is the core of the Transformer.

### 4.1 Queries, keys, and values

Each hidden vector is projected into three vectors:

```text
Q = X W_Q
K = X W_K
V = X W_V
```

Interpretation:

- **Query (Q):** what this token is looking for.
- **Key (K):** what this token can offer.
- **Value (V):** the information this token carries.

In the code, one fused linear layer produces all three:

```text
X (B, T, C)  --Linear(C, 3C)-->  (B, T, 3C)  --split-->  Q, K, V
```

### 4.2 Scaled dot-product attention

For each head `h`, reshape to `(B, H, T, d_k)`. The attention score between
query position `i` and key position `j` is:

```text
S_ij = (Q_i · K_j) / sqrt(d_k)
```

The dot product measures alignment. The `1 / sqrt(d_k)` scaling keeps the
variance of the scores roughly constant as `d_k` grows; without it, softmax
would saturate and gradients would vanish.

In matrix form:

```text
S = Q K^T / sqrt(d_k)        shape: (B, H, T, T)
```

### 4.3 Causal mask

A decoder-only language model must not see the future. We add a mask:

```text
M_ij = 0      if j <= i
M_ij = -inf   if j > i
```

Then:

```text
S_masked = S + M
```

After softmax, every `j > i` gets weight `exp(-inf) = 0`. Therefore token `i`
can only attend to tokens `0..i`.

This is implemented as a lower-triangular boolean mask and
`masked_fill(~mask, -inf)` in `model/attention.py`.

**Why it matters.** During training, the model predicts token `t+1` from
tokens `0..t`. If token `t+1` could attend to itself, the task would be
trivial and the model would learn nothing useful. The causal mask enforces
the next-token-prediction constraint.

### 4.4 Softmax and weighted values

```text
A = softmax(S_masked, dim=-1)
O = A V
```

`A_ij` is the attention weight from position `i` to position `j`. The output
`O_i` is a weighted average of the value vectors it is allowed to see.

### 4.5 Multiple heads

One attention head can only model one kind of relationship. Multi-head
attention runs `H` attention operations in parallel on different learned
subspaces:

```text
head_h = Attention(Q W_Q^h, K W_K^h, V W_V^h)
MultiHead(X) = Concat(head_1, ..., head_H) W_O
```

Shapes:

```text
Q, K, V per head:  (B, H, T, d_k)
scores:            (B, H, T, T)
head output:       (B, H, T, d_k)
concatenated:      (B, T, C)
final projection:  (B, T, C)
```

**Code:** `model/attention.py` (`CausalSelfAttention.forward`).

---

## 5. Layer normalization

**What it does.** Normalizes each token's hidden vector to have zero mean and
unit variance, then applies a learned scale and shift.

For a vector `x` of dimension `C`:

```text
mu = (1/C) sum_i x_i
var = (1/C) sum_i (x_i - mu)^2
x_hat = (x - mu) / sqrt(var + eps)
y = gamma * x_hat + beta
```

`gamma` and `beta` are learned. `eps` prevents division by zero.

**Why it is needed.** It stabilizes activations and gradients, making deep
networks easier to train. AbhiAI uses **pre-LayerNorm**:

```text
x = x + Attention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

Pre-LN keeps the residual path clean and is the standard choice in GPT-2 and
modern Transformers.

**Code:** `model/transformer_block.py` (`TransformerBlock`).

---

## 6. Residual connections

Each sub-layer is wrapped in a residual connection:

```text
x_out = x_in + f(x_in)
```

**Why it is needed.** The identity path lets gradients flow directly from the
loss to earlier layers. Without residuals, very deep networks suffer from
vanishing or exploding gradients. Residuals also make it easy for a layer to
learn "do nothing" by driving `f(x)` toward zero.

**Code:** `model/transformer_block.py` (`x = x + self.attn(...)` and
`x = x + self.mlp(...)`).

---

## 7. Feed-forward network (MLP)

Attention mixes information **between** tokens. The MLP transforms each token
**independently**:

```text
h = GELU(x W_1 + b_1)
y = h W_2 + b_2
```

Shapes with the default `mlp_ratio = 4`:

```text
W_1: (C, 4C)
W_2: (4C, C)
```

GELU (Gaussian Error Linear Unit) is a smooth activation:

```text
GELU(x) = x * Phi(x)
```

where `Phi` is the standard normal CDF. The implementation uses the common
tanh approximation.

**Why it is needed.** The MLP adds nonlinearity and capacity. Stacking linear
layers without a nonlinearity would collapse into a single linear
transformation.

**Code:** `model/transformer_block.py` (`MLP`).

---

## 8. The Transformer decoder block

One block is:

```text
+--------------------------------------------------+
| x --------------------------------------------+  |
|   |                                           |  |
|   +--> LayerNorm --> Causal Attention --> (+) -+  |
|   |                                           |  |
|   +--> LayerNorm --> MLP --------------> (+) ----+
+--------------------------------------------------+
```

Stacking `L` blocks increases the model's ability to represent complex
patterns. AbhiAI uses `L = 4` by default.

**Code:** `model/transformer_block.py` (`TransformerBlock`),
`model/gpt.py` (`GPT.transformer.h`).

---

## 9. Language-modeling head and next-token prediction

After the final LayerNorm, a linear layer maps each hidden vector to logits
over the vocabulary:

```text
logits = h W_lm        shape: (B, T, V)
```

AbhiAI ties the LM head to the token embedding matrix:

```text
W_lm = E_token^T
```

Weight tying saves `V * C` parameters and often improves small models.

**Training target.** For an input sequence `x = [x_0, ..., x_{T-1}]`, the
targets are shifted by one:

```text
input:  x_0, x_1, ..., x_{T-1}
target: x_1, x_2, ..., x_T
```

The model learns:

```text
P(x_t | x_0, ..., x_{t-1})
```

**Code:** `model/gpt.py` (`GPT.forward`).

---

## 10. Cross-entropy loss and perplexity

For one position with logits `z` and correct token `y`:

```text
p = softmax(z)
loss = -log(p_y)
```

For a batch of `N` predicted tokens:

```text
L = -(1/N) sum_{n=1}^{N} log p(y_n)
```

**Why cross-entropy?** It is the negative log-likelihood of the correct token
under the model's distribution. Minimizing it maximizes the probability the
model assigns to the actual next token. It also penalizes confident wrong
predictions very strongly.

**Perplexity** is:

```text
PPL = exp(L)
```

It can be read as the effective number of equally likely choices the model is
uncertain between. Lower is better. A loss of `2.0` gives `PPL ≈ 7.39`.

**Code:** `model/gpt.py` uses `F.cross_entropy(..., ignore_index=-100)`;
metrics are computed in `training/pretrain.py` and `training/evaluate.py`.

The `ignore_index=-100` is essential for SFT: prompt tokens are labelled
`-100` and do not contribute to the loss.

---

## 11. Backpropagation

Backpropagation computes the gradient of the loss with respect to every
parameter using the chain rule.

For a composition:

```text
L = f(g(h(x)))
```

the chain rule gives:

```text
dL/dx = (dL/df) * (df/dg) * (dg/dh) * (dh/dx)
```

In a Transformer, gradients flow backward through:

1. cross-entropy and the LM head,
2. the final LayerNorm,
3. each residual branch (attention and MLP),
4. every LayerNorm, linear layer, and embedding.

PyTorch's autograd records the forward operations and applies the chain rule
automatically when `loss.backward()` is called. We do not implement
backpropagation manually; we implement the forward architecture and rely on
PyTorch's correct automatic differentiation.

**Code:** `loss.backward()` in `training/pretrain.py` and
`training/finetune.py`.

---

## 12. Gradient descent and AdamW

The simplest update is stochastic gradient descent:

```text
theta = theta - lr * grad
```

AbhiAI uses **AdamW**, which maintains a moving average of gradients and
squared gradients:

```text
m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
m_hat = m_t / (1 - beta1^t)
v_hat = v_t / (1 - beta2^t)
theta = theta - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * theta)
```

`m` is the first moment (mean), `v` is the second moment (uncentered
variance), and the bias corrections compensate for the zero initialization
of `m` and `v`. AdamW applies weight decay directly to the parameters rather
than through the gradient, which is why it is called "decoupled" weight
decay.

**Learning-rate schedule.** AbhiAI uses linear warmup followed by cosine
decay:

```text
warmup:  lr(t) = lr_max * (t + 1) / warmup_steps
cosine:  lr(t) = lr_min + 0.5 * (1 + cos(pi * progress)) * (lr_max - lr_min)
```

Warmup avoids large early updates; cosine decay reduces the learning rate as
training converges.

**Code:** `model/gpt.py` (`configure_optimizer`),
`training/utils.py` (`get_lr`).

---

## 13. Training loop and gradient accumulation

One optimisation step:

```text
for each micro-batch:
    x, y = sample random contiguous window
    logits, loss = model(x, y)
    (loss / accumulation_steps).backward()
clip gradients
optimizer.step()
optimizer.zero_grad()
```

The effective batch size is:

```text
effective_batch = batch_size * grad_accum_steps
```

Gradient accumulation reduces peak memory because only one micro-batch of
activations is held at a time. It does not change the mathematical objective;
it approximates a larger batch by summing gradients.

**Memory-mapped data.** `train.bin` and `val.bin` are `uint16` arrays on disk.
`np.memmap` exposes them as arrays without loading the whole file into RAM.
`get_batch` samples random contiguous windows of `block_size + 1` tokens.

**Code:** `training/pretrain.py`, `training/dataset.py` (`get_batch`,
`PretrainDataset`), `training/prepare_data.py` (streaming preprocessing).

### 13.1 Checkpoint format

Checkpoints are written atomically (temporary file, then rename) to
`~/.abhiai/checkpoints/` or the configured `training.checkpoint_dir`:

```text
{
  "model_state_dict": ...,
  "optimizer_state_dict": ...,
  "step": ...,
  "best_val_loss": ...,
  "config": {model config},       # used to rebuild GPT
  "app_config": {full config}     # used to resume training
}
```

`model_config_from_dict()` accepts either a model-config dictionary or the
legacy flat format. `GPT.load_checkpoint()` rebuilds the architecture before
loading weights, so no external architecture file is needed at inference
time. The checkpoint reload test asserts that logits before and after a
save/load are identical.

**Code:** `model/gpt.py` (`GPT.save_checkpoint`, `GPT.load_checkpoint`),
`training/utils.py` (`save_training_checkpoint`), `model/paths.py`.

---

## 14. Pretraining vs supervised fine-tuning

### Pretraining

- Data: raw educational text.
- Objective: predict the next token everywhere.
- Loss: cross-entropy over all tokens.
- Result: a model that models the statistical structure of the corpus.

### Supervised fine-tuning (SFT)

- Data: instruction-response pairs.
- Prompt format:

```text
<|user|>
{instruction}
<|end|>
<|assistant|>
{response}
<|end|>
```

- Objective: predict the assistant response given the instruction.
- Loss: cross-entropy only on response tokens. Prompt labels are `-100`.
- Shifting: the dataset returns `input_ids[:-1]` and `labels[1:]`, so the
  logits at position `t` are trained to predict token `t+1`. This is the same
  next-token alignment used in pretraining. Without the shift, the model
  would learn to copy the current token instead of predicting the next one.
- Prompt consistency: `format_chat_prompt()` is the single source of truth
  for the prompt used by both SFT and inference.
- Result: a model that follows the chat format.

The SFT stage starts from **our own pretrained checkpoint**, never from an
external model. This distinction is central to the project.

**Code:** `model/tokenizer.py` (`format_sft_example`),
`training/dataset.py` (`SFTDataset`, `collate_sft`),
`training/finetune.py`.

---

## 15. Autoregressive generation and sampling

Generation repeats:

```text
context = prompt
for step in range(max_new_tokens):
    logits = model(context)[:, -1, :]
    next_token = sample(logits)
    context = concat(context, next_token)
```

### Temperature

```text
logits = logits / temperature
```

- `temperature < 1` sharpens the distribution (more conservative).
- `temperature > 1` flattens it (more diverse).
- `temperature -> 0` approaches greedy decoding.

### Top-k

Keep only the `k` highest logits; set the rest to `-inf`.

### Top-p (nucleus)

Sort tokens by probability, keep the smallest set whose cumulative
probability is at least `p`, and drop the rest. This adapts the candidate set
to the model's confidence.

### Repetition penalty

Tokens already in the sequence have their logits reduced (or increased, for
negative logits), which discourages loops.

**Code:** `model/generate.py`.

---

## 16. Parameter-count formula

With bias disabled and tied embeddings:

```text
token embedding:      V * C
position embedding:   T_max * C
per layer:
  attention:          4 * C^2        (Q, K, V, output projections)
  MLP:                8 * C^2        (C -> 4C -> C)
  LayerNorm:          4 * C          (two vectors of gamma and beta)
final LayerNorm:      2 * C
LM head:              0              (tied to token embedding)
```

Total:

```text
params = V*C + T_max*C + L*(12*C^2 + 4*C) + 2*C
```

For the default configuration:

```text
V=8192, C=256, T_max=256, L=4

token embedding      2,097,152
position embedding      65,536
4 layers            3,149,824
final LayerNorm            512
--------------------------------
total               5,313,024
```

The report is generated by:

```bash
python scripts/param_report.py
```

If `tie_weights: false`, add another `V * C` for the LM head.

---

## 17. Code map

| Concept | File | Key symbol |
| --- | --- | --- |
| Configuration | `model/config.py` | `AppConfig`, `load_config` |
| Runtime paths | `model/paths.py` | `runtime_root`, `default_checkpoint_dir` |
| BPE tokenizer | `model/tokenizer.py` | `BPETokenizer` |
| Embeddings (model) | `model/gpt.py` | `GPT.tok_emb`, `GPT.pos_emb` |
| Embeddings (standalone) | `model/embeddings.py` | `GPTEmbeddings` |
| Attention | `model/attention.py` | `CausalSelfAttention` |
| Causal mask | `model/attention.py` | `make_causal_mask` |
| MLP + block | `model/transformer_block.py` | `MLP`, `TransformerBlock` |
| Full model | `model/gpt.py` | `GPT` |
| Sampling | `model/generate.py` | `generate`, `filter_top_k`, `filter_top_p` |
| Data preparation | `training/prepare_data.py` | `prepare_data` |
| Datasets | `training/dataset.py` | `PretrainDataset`, `SFTDataset` |
| Pretraining | `training/pretrain.py` | `train` |
| SFT | `training/finetune.py` | `finetune` |
| Evaluation | `training/evaluate.py` | `evaluate_checkpoint` |
| Backend service | `backend/service.py` | `ModelService`, `chat` |
| API routes | `backend/app.py` | `create_app`, `get_service` |
| Frontend client | `frontend/src/api.js` | `sendChat`, `getModelInfo`, `planTrip`, feedback helpers |
| Frontend UI | `frontend/src/App.jsx`, `frontend/src/components/TripPlanner.jsx` | `App`, `TripPlanner`, message views |
| Route planner | `backend/trip_planner.py` | query parsing, path search, ranking, overlays |
| Route provenance | `backend/route_sources.py`, `backend/route_overlays.py` | freshness checks, licensed merge gates |
| Tests | `tests/` | 147 tests across tokenizer, model, generation, API, retrieval, planner, ranker, overlays |

---

## 18. What the tests verify

- **Tokenizer:** encode/decode round-trip, Unicode, code, special tokens,
  save/load, byte fallback.
- **Causal masking:** attention weights are zero above the diagonal, and
  changing future tokens does not change past logits.
- **Forward pass:** logits shape, finite loss, gradient flow, ignore index.
- **Checkpoints:** save and reload produce identical logits.
- **Generation:** top-k/top-p filtering, greedy decoding, EOS stopping.
- **Data:** memmap dataset shapes, next-token shift, SFT prompt masking, and
  SFT next-token alignment (`input_ids[:-1]`, `labels[1:]`).
- **Pipeline:** tiny tokenizer -> streaming data -> training -> checkpoint ->
  generation, run end to end.
- **Backend:** health, model info, training status, chat, route planning,
  feedback, source freshness, overlays, and request validation, using a fake
  model service so tests stay fast.

Run:

```bash
python -m pytest
```

---

## 19. Application layer

The model is exposed through a local FastAPI service and a React/Vite client.
No external inference API is involved.

```text
Browser (React)
    |
    |  POST /chat, GET /health, GET /model/info, GET /training/status
    v
FastAPI (backend/app.py)
    |
    |  prompt formatting + tokenization + sampling
    v
ModelService (backend/service.py)
    |
    |  torch.load(map_location="cpu")
    v
~/.abhiai/checkpoints/sft/ckpt_final.pt
```

Checkpoint selection order:

1. `ABHIAI_CHECKPOINT`, if set.
2. `~/.abhiai/checkpoints/sft/ckpt_final.pt`.
3. `~/.abhiai/checkpoints/sft/ckpt_best.pt`.
4. `~/.abhiai/checkpoints/ckpt_final.pt`.
5. `~/.abhiai/checkpoints/ckpt_best.pt`.
6. `~/.abhiai/checkpoints/ckpt_latest.pt`.

The service loads the tokenizer next to the checkpoint when available. For SFT
checkpoints it wraps the user message with `format_chat_prompt()`, the same
function used during SFT data construction, so training and inference prompts
cannot drift apart.

Generation is guarded by a process-local lock because the CPU model is shared
across requests. The model context is cropped to `block_size` inside
`generate()`, so long prompts do not crash the forward pass.

The frontend is a static Vite build. In development, Vite proxies `/api/*` to
`http://127.0.0.1:8000/*` and strips the prefix. In production, the backend
mounts `frontend/dist` at `/`, and the client calls the API without a prefix.

Because the backend runs in WSL2 and the Vite process uses the Windows Node
installation, start uvicorn with `--host 0.0.0.0`. Binding only to `127.0.0.1`
inside WSL can make the Windows-side proxy and browser unable to reach it.

---

## 20. Further reading

- Vaswani et al., *Attention Is All You Need* (2017).
- Radford et al., *Language Models are Unsupervised Multitask Learners*
  (GPT-2, 2019).
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3, 2020).
- Karpathy, *nanoGPT* (educational reference implementation).
- Sennrich et al., *Neural Machine Translation of Rare Words with Subword
  Units* (BPE, 2016).
