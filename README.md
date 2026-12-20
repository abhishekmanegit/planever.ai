# AbhiAI

AbhiAI is a from-scratch, GPT-style language model and educational chatbot
project for college students. It does **not** call OpenAI, Gemini, Claude,
Groq, Hugging Face inference, or any other external LLM API. It does **not**
load pretrained LLM weights. The tokenizer, Transformer, training loop,
sampling code, and checkpoints are implemented in this repository.

> **Current status:** the base model was continued to 2,000 steps on a
> 2.87M-token technical corpus (validation loss 4.66, down from 5.16), then
> SFT-trained for 600 steps on 298 curated examples. A small-talk pass was
> then trained on ~1,700 mixed examples (authored prompts + a strict
> DailyDialog subset + technical replay). A technical SFT v3 pass then trained
> on 1,852 examples covering 204 concepts, including ~20% small-talk replay;
> the new checkpoint is deployed to `~/.abhiai/checkpoints/sft/` with the
> previous checkpoint backed up. Joke requests are routed to a separate
> 5.3M-parameter humor specialist, so the model generates original jokes
> instead of replaying a fixed bank; a curated bank remains available as an
> optional fallback. Greetings, thanks, acknowledgements, goodbyes, common
> Marathi small talk, and a curated bank of everyday questions are handled
> deterministically. Search answers use only retrieved content, and follow-ups
> are rewritten against the previous topic. A larger v3 continuation
> on 12.88M mixed technical/general tokens improved base validation loss to
> 4.47, but its SFT evaluation regressed, so v3 is not deployed. Core CS topics are noticeably better, but CAP, recursion, unseen
> topics, long answers, and code generation remain unreliable. Jokes are
> original but often uneven. The backend now keeps short per-session memory,
> handles "not funny" and "don't repeat", reranks joke candidates, and logs
> joke feedback for future training. General-knowledge questions outside its
> computer-science scope now go through an optional grounded-search layer: the
> backend retrieves public web/Wikipedia results, returns an extractive answer
> without showing reference links, and refuses when no reliable evidence is available. Search
> only supplies source text; no external LLM is called. A direct-preference
> optimisation (DPO) pipeline now exists and has been trained experimentally,
> but the SFT checkpoint remains deployed because the first DPO runs slightly
> reduced technical evaluation scores. Follow-up questions now reuse the last
> topic: short prompts such as “why?”, “why it is used”, “where it is used”,
> “tell me more”, “give an example”, and “what is it used for” are rewritten
> against the previous question. Common computer-science topics use curated
> structured replies; every other topic carries the previous subject into search
> so answers like “where it is used” do not become standalone fragments. A 10,140-example natural-answer SFT mix
> built from documented Hugging Face datasets improved natural-eval F1 from
> 0.189 to 0.214 but regressed fixed-eval F1 from 0.301 to 0.268; weight blends
> with the deployed model also failed to improve both sets, so that checkpoint
> is not deployed. A second 8,457-example replay-heavy HF mix was also trained;
> it stayed close on fixed eval but raw samples were still poor, so it was not
> deployed. Later 13,483-example expanded and 1,795-example code-focused HF
> mixes were trained as well; the expanded run was marginal and the code run
> overfit badly, so neither was deployed. The current deterministic/common-reply
> and structured-search layers remain in use. Arithmetic and simple word
> problems are answered by a deterministic math handler rather than the model.
> It is **not** a production tutor.
> This README reports exactly what has been run, not what is planned.

---

## 1. What is implemented

| Area | Status |
| --- | --- |
| Byte-level BPE tokenizer trained on our corpus | Done, verified |
| Token/position embeddings | Done, verified |
| Causal multi-head self-attention | Done, causal-mask test passes |
| Pre-LayerNorm Transformer blocks | Done, verified |
| Feed-forward MLP + residuals | Done, verified |
| Weight-tied LM head | Done, verified |
| Autoregressive generation | Done, verified |
| Temperature / top-k / top-p / repetition penalty | Done, verified |
| Streaming data cleaning + deduplication | Done, verified |
| Memory-mapped token datasets | Done, verified |
| AdamW, warmup, cosine decay, gradient clipping | Done, verified |
| Gradient accumulation + configurable batch size | Done, verified |
| Checkpoint save/resume/load | Done, verified |
| Pretraining loop + metrics + perplexity | Done, 2,000-step run completed |
| Supervised fine-tuning (masked prompt loss) | Done; v3 pass deployed, 300-step run historical |
| FastAPI backend | Done, local model service + 9 endpoints |
| React frontend | Done, Vite production build verified |
| India route planner MVP | Done, multi-leg alternatives + animated UI |
| Route data Phase 1 | Done, validated source graph + provenance + digest |
| Trip intent and ranking Phase 2 | Done, smart queries, filters, profiles, rank reasons |
| Feedback and local ranker Phase 3 | Done, route feedback + trained pairwise ranker |
| Source freshness Phase 4 | Done, reachability checks + cached freshness status |
| Licensed export overlays Phase 5 | Done, redistributable local schedule/fare overlays with freshness gates |
| Grounded web search with hidden source metadata | Done, Wikipedia + Tavily providers |
| Direct preference optimisation (DPO) | Implemented + trained; experimental, not deployed |
| Backend API, scope, retrieval, and planner tests | Done, full suite 147 tests |
| End-to-end local check | Done, backend served built UI and generated a reply |
| Educational documentation | This file + `docs/ARCHITECTURE.md` + `data/README.md` |

---

## 2. Development environment

Measured on the machine used for this build:

- **OS:** WSL2 on Windows
- **CPU:** AMD Ryzen 5 7520U, 4 cores / 8 threads
- **RAM:** 7.4 GB total, ~6.2 GB available
- **GPU:** none (`nvidia-smi` absent, `torch.cuda.is_available() == False`)
- **Python:** 3.12.3
- **PyTorch:** 2.15.0 CPU
- **Node:** v22.14.0 available through the Windows installation
- **Disk:** ~36 GB free on the project drive

Because the project is on a OneDrive mount, the virtual environment and all
generated artifacts are stored on the fast Linux filesystem:

```text
~/.venvs/abhiai                 # virtual environment (linked as .venv)
~/.abhiai/data/processed        # tokenizer, train.bin, val.bin, SFT data
~/.abhiai/checkpoints           # pretraining checkpoints
~/.abhiai/checkpoints/sft       # instruction-tuned checkpoints
```

Override the runtime location with `ABHIAI_HOME`. The raw corpus stays in
`data/raw` because it is small and useful to version.

---

## 3. Realistic model configuration

CPU-only training is the constraint. The default configuration is:

```text
vocabulary       8,192
context length   256 tokens
layers           4
attention heads  4
embedding width  256
dropout          0.1
optimizer        AdamW
parameters       5.31M (tied input/output embeddings)
```

This is small enough to train on the CPU, but large enough to demonstrate the
full architecture. A 5M-parameter model trained on ~11 MB of technical text
cannot compete with a modern chatbot. It can, however, learn the mechanics and
produce text in the style of its training distribution after real training.

---

## 4. Verified results

### 4.1 Tests

```text
147 passed
```

Coverage includes tokenizer round-trips, special tokens, save/load, byte
fallback, attention shapes, causal masking (future tokens cannot change past
logits), forward pass, loss, gradients, parameter count, checkpoint reload,
top-k/top-p sampling, EOS stopping, dataset batching, SFT prompt masking and
next-token alignment, preference-pair collation and DPO loss, a tiny
end-to-end pipeline, the backend health, model-info, training-status, chat,
and validation endpoints, joke intent and feedback handling, out-of-scope
refusal before generation, query rewriting, grounded retrieval, source-metadata
output, and the optional search flag.

### 4.2 Tokenizer

```text
Corpus:            1,822,112 characters (123 documents)
Vocabulary:        8,192
Learned merges:    7,929
Compression:       4.54 characters/token on a 200k-character sample
```

### 4.3 Tiny synthetic smoke run

This run is intentionally tiny and uses a synthetic corpus, not the real
educational data.

```text
Model:             135,808 parameters
Architecture:      2 layers, 2 heads, d_model=64, context=64
Training:          6 steps, batch 4 x grad-accum 2
Train loss:        6.2469 -> 6.0292
Validation loss:   6.2208 -> 6.0356
```

### 4.4 Real-corpus pretraining run (2,000 steps)

```text
Corpus:            334,217 train tokens / 41,097 validation tokens
Model:             5,313,024 parameters
Training:          2,000 steps, batch 4 x grad-accum 4 x 256 tokens
Tokens per step:   4,096
Tokens seen:       8,192,000 (~24.5 epochs over the training split)
Train loss:        9.0567 -> 3.9979
Validation loss:   5.1647 (20-step eval at step 2,000)
100-step eval:     5.1258, perplexity 168.31
Best checkpoint:   step 1,800, validation loss 5.1163 (20-step eval)
Wall time:         ~2.6 hours on CPU, including a resume from step 600
```

The validation curve is noisy because the validation set is small. The
100-step evaluation is a more stable comparison; on it, `ckpt_final.pt`
slightly outperformed `ckpt_best.pt` (5.1258 vs 5.1410).

This is a real trained base model, not a chatbot. It has learned the style and
vocabulary of the corpus, but it has not learned to follow instructions.

### 4.4b Continued pretraining on the expanded corpus (v2)

The first run overfit: 334K unique tokens for 24.5 epochs. The v2 corpus adds
paragraphs filtered from WikiText-103 (CC BY-SA 4.0) with whole-term keyword
matching, without changing the tokenizer or architecture.

```text
Corpus:            2,874,193 train tokens / 132,570 validation tokens
                   (original corpus + 9.39M characters of technical text)
Training:          2,000 steps, batch 4 x grad-accum 4 x 256 tokens
Tokens seen:       8,192,000 (~2.85 epochs)
Train loss:        6.1704 -> ~4.5 (noisy at the end)
Best val loss:     4.6596 at step 1,900 (perplexity ~105.6)
Old base val:      5.1647 (perplexity ~175)
Wall time:         ~2 hours, run in resumable chunks on CPU
```

This is a real improvement in language modelling, not a claim of fluent
answers. The base model is still tiny and needs SFT to follow instructions.

### 4.5 Generation check

The final base model produces educational-style text, but it rambles and
does not reliably answer the prompt:

```text
Prompt: Data structures and algorithms are
Output: Data structures and algorithms are often used to be used to store
the data to be stored in a particular data or memory address is more disk,
which is stored in the data and thus by most common implementation ...

Prompt: Explain what a database index is in simple terms.
Output: A foreign key has a table that is often referred to as an integer
or a candidate key, or the foreign key is defined as a foreign keys of
primary key in the join ...
```

This is honest evidence that pretraining and sampling work. The SFT stage is
required before the model can behave like a tutor.

### 4.6 Supervised fine-tuning run (300 steps)

```text
SFT data:          172 train examples / 20 validation examples
Base checkpoint:   ~/.abhiai/checkpoints/ckpt_final.pt
Training:          300 steps, batch 4 x grad-accum 4
Train loss:        5.5301 -> 1.3445
Validation loss:   5.4311 -> 1.3273
Validation PPL:    3.77 (on the SFT validation set, not comparable to the
                   pretraining perplexity above)
Wall time:         ~22 minutes on CPU
```

The SFT model now follows the chat format, but the content is still
unreliable. Example:

```text
Prompt: What is polymorphism in Java?
Output: Gradientsumulative probability reaches a subclass object and a
class's actual value from the object's correct method ...
```

The small base model and the small synthetic SFT set are the main limits.
This is a real SFT run, not a claim of tutor-quality answers.

### 4.6b Curated SFT run (v2, 600 steps)

```text
SFT data:          298 train / 38 validation examples
                   (54 concepts, 6 question styles; validation holds out concepts)
Base checkpoint:   ~/.abhiai/checkpoints/v2/ckpt_best.pt (val 4.66)
Training:          600 steps, batch 4 x grad-accum 4, LR 1e-4
Train loss:        5.6943 -> 0.6834
Validation loss:   4.9404 at step 50 (unseen concepts) -> 6.2106 at step 600
Wall time:         ~14 minutes on CPU
```

The validation split is deliberately harder than the old one: it contains
concepts that never appear in training, so the rising validation loss measures
memorisation, not a regression on the training distribution. In practice this
checkpoint answers many curated questions correctly:

```text
Q: Define binary search.
A: Binary search finds a target in a sorted array by comparing it with the
   middle element and discarding the half that cannot contain it. It takes
   O(log n) time.
```

Longer answers still repeat or drift, and unseen topics remain unreliable.
This v2 SFT checkpoint is the base for the small-talk pass below.

### 4.6c Small-talk SFT run

```text
Small-talk data:   1,562 train / 187 validation (authored + DailyDialog)
Technical replay:  156 examples (all curated concepts are sampled)
Combined train:    1,718 examples / 225 validation examples
Base checkpoint:   v2 SFT ckpt_final.pt
Training:          900 steps, batch 4 x grad-accum 4, LR 1e-4, 60 warmup
Train loss:        ~1.4 -> ~0.6
Validation loss:   ~2.40 (mixed small-talk + technical validation)
Wall time:         ~13 minutes on CPU
Deployed:          sft_chat3/ckpt_best.pt (step 801) -> sft/ckpt_final.pt
```

The authored prompts include case and punctuation variants (`hi`, `Hi.`,
`HI!`) so lowercase chat input is in-distribution. DailyDialog is used only
for a small, strictly filtered subset; it is CC BY-NC-SA 4.0, so the derived
data is non-commercial and attributed. The generation repetition penalty was
also fixed to apply only to generated tokens, not the prompt; without that,
short echoes such as `hello -> Hello!` and `goodbye -> Goodbye!` were being
suppressed.

Representative deployed behaviour:

```text
Q: hi                    A: Hello! How can I help you today?
Q: thanks                A: You're welcome!
Q: ok                    A: Great! What would you like to do next?
Q: goodbye               A: Goodbye! Have a great day.
Q: define binary search  A: Binary search finds a target ... O(log n) time.
Q: What is a stack?      A: A stack is a first-in, first-out data structure...
```

Some phrasings still fail (`how are you?` and `who are you?` sometimes return
an age/identity answer, and `What is the CAP theorem?` can fall back to a
generic reply). The deployed checkpoint favours everyday conversation while
keeping the most common technical answers.

### 4.6d Technical SFT v3

```text
Concept bank:      204 topics (54 original + 150 new)
Technical train:   1,482 examples / 161 validation (split by topic)
Small-talk replay: 370 examples (~20% of training)
Combined train:    1,852 examples / 241 validation
Base checkpoint:   deployed smalltalk SFT ckpt_final.pt
Training:          900 steps, batch 4 x grad-accum 4, LR 8e-5, 60 warmup
Wall time:         ~19 minutes on CPU
Deployed:          sft_technical_v3/ckpt_final.pt -> sft/ckpt_final.pt
Backup:            ~/.abhiai/checkpoints/sft_backup_20261109_163806
```

A fixed 78-prompt evaluation set (`technical_eval.jsonl`) measures technical
seen/unseen questions, small talk, and simple code. It uses greedy decoding
and lexical token-F1 against reference answers:

```text
Category              Baseline    v3 final
Technical (seen)         0.373       0.599
Technical (unseen)       0.250       0.274
Small talk               0.354       0.341
Simple code              0.031       0.088
Overall                  0.261       0.301
```

The v3 checkpoint is more reliable on core topics such as polymorphism,
binary search, stacks, queues, and race conditions. Small talk is essentially
unchanged, with a small regression. The best-validation checkpoint was less
overfit and scored better on unseen topics, but it was noticeably weaker on
core topics, so the final checkpoint was deployed. The model still garbles
long explanations and cannot write reliable code; code needs its own SFT pass.

### 4.6e Generative humor: joke specialist

Humor was tested as an SFT task, then split into a separate model so it could
not degrade technical answers. The final design is a **two-model router**:

```text
Main model:        technical SFT v3, 5.31M parameters, unchanged
Humor model:       humor SFT v4, 5.31M parameters, joke requests only
Humor checkpoint:  ~/.abhiai/checkpoints/humor/ckpt_final.pt
Joke mode:         generate (default), retrieve, or fallback
                   controlled by ABHIAI_JOKE_MODE
Humor disable:     ABHIAI_HUMOR_DISABLE=1 routes jokes to the main model
```

Humor SFT data was built from 104 curated jokes plus generated,
category-consistent one-liners. Four passes were evaluated:

```text
Pass   Training data                         Humor result
v1     104 curated + 160 template jokes     format 0.90, word salad
v2     104 curated, 8 prompt variants       format 0.93, word salad
v3     104 curated + 240 coherent jokes     format 0.93, word salad
v4     104 curated + 2,400 large corpus     format 0.97, best grammar
```

v4 used category-consistent subject/reason pools and technical/small-talk
replay. It reached humor format `0.97`, copy rate `0.00`, 4-gram overlap
`0.52`, distinct-2 `0.51`, and repetition `0.00`. It still produced weak or
garbled punchlines, and its technical score fell to `0.279` overall (code
repetition `0.301`), so it is **not** the main model. It is loaded only for
joke requests; technical questions still use the v3 checkpoint at `0.302`
overall.

The backend detects joke intent, sends it to the humor model with
joke-specific decoding (`temperature >= 0.7`, `max_new_tokens <= 80`), and for
explicit topics retries up to three times to prefer a joke that mentions the
topic. `ABHIAI_JOKE_MODE=retrieve` restores the curated 104-joke bank;
`fallback` uses the bank only when generated text fails a basic format check.

Representative generated replies from the running backend:

```text
Q: Tell me a joke.
A: Why did the router take a vacation? Because of a cache that never connected.

Q: Invent a joke about programming.
A: Why did the exception quit? Because of a test case it could not handle.

Q: Tell me a joke about databases.
A: Why did the database take a vacation? Because of a schema with no answers.
```

Topic control is still uneven: a coffee request may produce a joke that does
not mention coffee, and punchlines are often nonsensical. At 5.3M parameters
the model has learned joke shape, but not reliable semantic humor. Reliable,
polished jokes still come from the curated bank or a larger model.

### 4.6f Conversation memory and joke feedback

The first feedback test exposed a state problem: `not funny` and
`i said not funny` fell through to small-talk SFT and produced
`Thank you! I'm glad to hear it.` twice. The backend is now session-aware:

```text
Session memory:     last intent, last joke, last topic, and recent jokes
Feedback intents:   "not funny", "bad joke", "i said not funny", "dont repeat"
Negative response:  apologise, avoid the old joke, generate a different one
Escalation:         after two negative joke turns, stop offering jokes
Positive feedback:  "haha", "that was funny", "good one" gets an acknowledgement
Plural requests:    "tell me some crazy jokes" returns up to three jokes
Candidate reranking: format, topic match, known words, category consistency
Feedback log:       ~/.abhiai/feedback/jokes.jsonl (positive/negative labels)
```

The UI also shows **Not funny** and **Another** buttons on generated joke
messages. Jokes are still generated by the 5.3M humor specialist, and quality
is uneven. `ABHIAI_JOKE_MODE=retrieve` uses only the curated bank;
`ABHIAI_JOKE_MODE=fallback` uses the bank when a generated reply fails the
format check.

Representative fixed exchange:

```text
Q: tell me some crazy jokes
A: 1. ...
   2. ...
   3. ...

Q: not funny
A: Fair enough—that one didn't land. Here's a different one:
   ...

Q: i said not funny
A: You're right—I'll stop with the jokes. Want a technical question or a different topic?
```

The remaining quality bottleneck is the model, not the routing. A 5.3M model
can learn joke shape but cannot reliably bind subjects and punchlines into a
funny, novel joke. See the roadmap in section 9 for the proposed quality path.

### 4.6g Out-of-scope questions and honest refusal

The model still hallucinates when asked about general knowledge. The backend
now checks answerability before generation:

```text
Scope data:       data/technical_scope.txt (1,769 CS phrases)
Allowed:          small talk, code requests, and known CS/technical questions
Refused:          unrelated information questions with an apology
API intent:       unknown
Generation:       skipped for refused questions (0 tokens)
```

Representative exchange:

```text
Q: who is prime minister of india
A: I'm sorry, but I don't have reliable information about that, and I don't
   want to invent an answer. I'm a small model focused on computer science.
   Ask me about algorithms, data structures, programming, databases,
   networks, or operating systems.

Q: What is a stack?
A: <normal generated technical answer>
```

The gate is phrase-based, not semantic. It deliberately favours an honest
refusal over a confident hallucination, but an unusual technical phrasing can
still be refused, and a general question that happens to contain a known term
can still reach the model.

### 4.6h Grounded web lookup without visible citations

When a question is outside the technical scope, asks for a definition
(`what is ...`), asks for fresh information (`latest`, `current`, elections,
officeholders), or the user explicitly forces search, the backend tries
retrieval instead of guessing. Personal-memory questions such as `what is my
name` are answered directly and never sent to search:

```text
Default providers:  Tavily keyless (experimental) -> Wikipedia no-key fallback
Mode:               backend-orchestrated, extractive, hidden source metadata
External LLM:       none; Tavily include_answer is disabled
API keys:           none; the keyed Tavily path was removed
```

The retrieval layer builds query variants (including `aamdar`/`amdar` -> `MLA`),
drops conversational filler such as `in brief`, uses Wikipedia search
suggestions for spelling corrections, parses MediaWiki extracts plus infobox
facts, ranks snippets against the question, and returns a short answer while
keeping source metadata internal. Definition questions merge Tavily and Wikipedia results
so introductory definitions beat marketing copy, while fresh/current questions
use the fastest available provider first. If no usable evidence is found, the
original honest refusal is returned.

Representative exchange:

```text
Q: who is the aamdar of ichlakranji?
A: - Incumbent: Rahul Awade.
   - Rahul Prakash Awade is the MLA for Ichalkaranji in Maharashtra, from the
     Bharatiya Janata Party (BJP).
```

API control:

```json
{"message": "who is the prime minister of india?", "use_search": true}
```

Relevant environment variables:

```text
ABHIAI_SEARCH_PROVIDER=auto|wikipedia|tavily|tavily-keyless|off
ABHIAI_SEARCH_KEYLESS=0         # disable experimental no-key Tavily fallback
ABHIAI_CONTACT=https://...      # optional contact URL for the Wikipedia UA
```

Search answers are only as good as the retrieved snippets. They can be
incomplete, outdated, or from a noisy page. Source metadata stays in the API
response for verification; the UI deliberately renders answer text only.

### 4.6i Preference fine-tuning experiment (DPO)

A lightweight DPO pipeline was added so the SFT model can learn from
chosen/rejected answer pairs without a reward model or external judge. The
reference model is a frozen copy of the SFT checkpoint, and the policy is our
own 5.31M-parameter model.

```text
Preference pairs:   367 total (330 train / 37 val)
Sources:            238 technical, 88 small-talk, 41 curated style/alignment
Objective:          DPO, beta=0.5, length-normalised response log-probability
Reference:          frozen ~/.abhiai/checkpoints/sft/ckpt_final.pt
Output:             ~/.abhiai/checkpoints/dpo/ckpt_final.pt
```

The full 120-step run raised the held-out preference margin from 0 to 1.95,
but technical token-F1 fell from 0.301 to 0.248. A conservative 40-step style
run (`~/.abhiai/checkpoints/dpo_style/ckpt_final.pt`, LR 2e-6, beta 0.3)
reached preference margin 0.18 and technical F1 0.290. Both runs avoid the
rude/unhelpful rejected responses on the preference validation set, but their
generated answers are not consistently more polite or useful, and the longer
full run degrades technical output. **The SFT checkpoint remains deployed.**
The DPO checkpoints are kept as reproducible experiments and can be tested
with `ABHIAI_CHECKPOINT=...`.

### 4.6j Hugging Face natural-answer SFT experiment

A 10,140-example natural-answer SFT mix was built from documented public
datasets and curated prompts. The converter keeps short explanatory answers,
filters roleplay/constraint-style prompts and placeholders, and leaves the
curated natural validation set unchanged.

```text
Sources:            smol-smoltalk 3,917 / OASST1 1,771 / Dolly 2,462 / curated 1,990
Base checkpoint:    deployed ~/.abhiai/checkpoints/sft/ckpt_final.pt
Steps:              300, LR 5e-5, CPU
Final train loss:   4.856479
Final val loss:     4.175141 (val PPL 65.049)
Fixed eval:         0.301 deployed -> 0.268 HF SFT
Natural eval:       0.189 deployed -> 0.214 HF SFT
Blends:             25% and 50% HF weights also failed to improve both eval sets
```

The HF SFT checkpoint writes fuller sentences but is more repetitive and
less reliable on fixed technical/common prompts. It was not deployed; the
deployed SFT checkpoint remains in service.

### 4.6j1 Replay-heavy Hugging Face SFT experiment

A second HF run mixed filtered HF pairs with a heavier replay of the project's
own technical, small-talk, and curated natural SFT data. The HF sources are the
same documented parquet exports from smol-smoltalk, OASST1, and Dolly used in
4.6j; license/provenance notes remain with those datasets.

```text
Train:              8,457 examples
Sources:            smol-smoltalk 980 / OASST1 1,770 / Dolly 1,491 /
                    technical replay 1,849 / smalltalk replay 1,125 /
                    curated natural 1,242
Validation:         505 examples from natural, technical, and small-talk sets
Base checkpoint:    deployed ~/.abhiai/checkpoints/sft/ckpt_final.pt
Steps:              300, LR 2e-5, CPU
Final train loss:   4.523767
Final val loss:     4.456496 (val PPL 86.185)
Fixed eval:         0.301 deployed -> 0.294 replay SFT
Natural eval:       0.189 deployed -> 0.196 replay SFT
```

Blends were also tested at 20%, 35%, and 50% replay weights. The 35% blend was
marginally higher on both aggregate scores (`0.303` fixed, `0.190` natural), but
the gain was within eval noise and raw samples still produced greetings or
word-salad for study, troubleshooting, translation, and technical prompts. It was
not deployed; the deployed SFT checkpoint remains in service.

### 4.6j2 Expanded Hugging Face SFT experiment

The next run added openly licensed conversational and code parquet sources:
UltraChat 200k (MIT), Magicoder-OSS-Instruct (MIT), glaive-code-assistant
(Apache 2.0), and the everyday-conversations config of SmolTalk (Apache 2.0).
Licenses and source URLs are recorded in `data/README.md` and
`~/.abhiai/data/processed/hf_expansion_sources.json`.

```text
Train:              13,483 examples
Sources:            ultrachat 2,499 / OASST1 1,353 / Dolly 1,186 /
                    smol-smoltalk 790 / smol-everyday 793 /
                    magicoder 1,200 / glaive 1,200 /
                    technical replay 1,849 / smalltalk replay 1,125 /
                    curated natural 1,488
Validation:         505 examples from natural, technical, and small-talk sets
Base checkpoint:    deployed ~/.abhiai/checkpoints/sft/ckpt_final.pt
Steps:              350, LR 1.5e-5, CPU
Final train loss:   4.973928
Final val loss:     4.556232 (val PPL 95.224)
Fixed eval:         0.301 deployed -> 0.302 expanded SFT
Natural eval:       0.189 deployed -> 0.195 expanded SFT
Fixed code eval:    0.088 deployed -> 0.048 expanded SFT
```

Blends at 15%, 30%, and 50% produced `0.297/0.188`, `0.308/0.191`, and
`0.302/0.184` on fixed/natural eval. The aggregate gains were tiny or mixed,
code regressed, and raw technical outputs were still unreliable. It was not
deployed.

### 4.6j3 Code-focused SFT experiment

A narrow run then trained only on short code answers plus a small replay of the
deployed model's strongest data sources.

```text
Train:              1,795 examples
Sources:            curated code 10 / glaive code 1,000 / magicoder code 3 /
                    technical replay 400 / smalltalk replay 190 /
                    curated natural 192
Validation:         505 examples from natural, technical, and small-talk sets
Base checkpoint:    deployed ~/.abhiai/checkpoints/sft/ckpt_final.pt
Steps:              250, LR 2e-5, CPU
Final train loss:   4.558460
Final val loss:     4.739312 (val PPL 114.356)
Fixed eval:         0.301 deployed -> 0.288 code SFT
Natural eval:       0.189 deployed -> 0.184 code SFT
Fixed code eval:    0.088 deployed -> 0.213 code SFT
```

The code checkpoint improved basic function prompts but overfit badly: fixed
repetition rose `0.010 -> 0.042`, natural repetition rose `0.003 -> 0.035`, and
non-code prompts produced more word-salad. Blends at 15%, 25%, and 35% kept code
near `0.090` while regressing natural eval. It was not deployed.

### 4.6k Follow-up handling

Follow-up messages are now resolved against the previous topic before search or
local generation. Short prompts such as “why?”, “why it is used”, “where it is
used”, “what is it used for”, “tell me more”, “give an example”, “what about
Python”, and “I mean Python” become explicit queries about the last subject.
Common CS subjects such as LLMs, AI, Java, Python, JavaScript, C, C++, SQL,
stacks, queues, recursion, databases, operating systems, networking, machine
learning, and RAG use curated four-line answers for these follow-ups. Unknown
subjects still carry the previous subject into search or local generation, and
the answer heading uses that subject instead of the fragment “it is”.

### 4.6l Deterministic math handling

The tiny local model is not reliable at arithmetic, so math is now handled before
search and generation by `backend/math_replies.py`. The handler is deterministic,
uses a safe AST parser rather than unrestricted evaluation, and returns a short
calculation plus answer. It covers direct expressions, percentages, percentage
change, averages, speed word problems, simple unit conversions, and linear
equations in one variable.

```text
What is 12 * 15?                       -> 12 × 15 = 180
What is 15% of 240?                    -> 36
Average of 4, 8, and 12                -> 8
Train covers 120 km in 2 hours         -> 60 km/h
Solve 2x + 3 = 11                      -> x = 4
Convert 72 km/h to m/s                 -> 20 m/s
```

Math replies bypass search and the local model, so they use zero generated
tokens and cannot be diverted by search snippets. Unsupported math still falls
back to the normal route.

### 4.7 Web application check

The backend was started against the SFT checkpoint, the built frontend was
served from the same process, and the API was exercised with `curl`:

```text
GET  /health          200, model_loaded=true, stage=sft, device=cpu
GET  /model/info      200, 5,313,024 parameters
POST /chat            200, 30 tokens in ~1.06 s
GET  /                200, text/html (built Vite app)
GET  :5173/api/health 200 through the Vite development proxy
```

Example reply (still imperfect, as expected):

```text
Prompt: What is a stack?
Output: A stack is a value is a a first-out data structure. A top item is
O(n). A, pop removes the most recent structure ...
```

The UI is functional; model quality remains the main limitation. After the v2
deployment the app returns the improved curated answers above. The backend and
frontend defaults were lowered to temperature 0.4 and repetition penalty 1.2 to
reduce drift. The interface now includes subtle entrance, hover, typing, and
ambient background animations, and static HTML/assets are served with no-cache
headers so a rebuild appears on refresh.

### 4.8 India trip planner MVP

The product direction changed from a generic chatbot to a focused India
door-to-door trip planner. The default UI view is now `Route Planner`, with the
chat view still available from the sidebar switch.

`POST /plan_trip` accepts `origin`, `destination`, `preference`, and `limit`.
It uses a deterministic local route graph, not the tiny language model, so the
answers are structured and repeatable. Preferences are `fastest`, `cheapest`,
`least_transfers`, and `comfortable`.

Verified example for `Hatkangale -> Tirupati` with `fastest`:

```text
Option 1: Train + Bus, 14h 37m, Rs 1,320, 2 changes
  Hatkanagale -> Miraj Junction -> Hubballi -> Tirupati

Option 2: Bus + Train, 14h 40m, Rs 1,350, 2 changes
  Hatkanagale -> Miraj Junction -> Hubballi -> Tirupati

Option 4: Direct Train, 20h 13m, Rs 445, no change
  Haripriya Express 17416, Hatkanagale -> Tirupati
```

The engine enumerates simple paths through a curated graph of stations, bus
legs, autos, cabs, walks, and landmarks, scores them by preference, and keeps
distinct alternatives. Each alternative exposes per-leg mode, service, duration,
fare, distance, frequency, confidence, highlights, warnings, and a copyable
plan. The animated UI shows comparison cards plus an expanded leg timeline.

The current graph uses public timetable references and regional road/bus
estimates. Timings and fares are indicative and must be confirmed before travel;
live schedules, crowd levels, and safety are intentionally not claimed. Full
suite after the MVP UI: `97` tests.

### 4.8b Route data Phase 1

Phase 1 replaced the embedded demo graph with an external, validated data layer:

```text
data/routes/sources.json   provenance, license, kind, redistribution rules
data/routes/places.json    44 places with aliases, coordinates, and source ids
data/routes/edges.json     86 source edges with mode, duration, fare, confidence
data/routes/graph.json     compiled artifact, generated by the build script
```

`python scripts/build_route_graph.py` validates schema versions, unique ids,
known endpoints, allowed modes/confidence, positive durations and distances,
and known source ids. It expands reversible edges into both directions and
writes `graph.json` with a SHA-256 `input_digest`. The same script with
`--check` fails if the compiled graph is stale.

`backend/route_graph.py` loads the compiled artifact into typed `Place` and
`Edge` records. `backend/trip_planner.py` now contains only routing logic and
returns `graphMeta` with counts, digest, and source licenses. Every leg carries
`source`, `dataConfidence`, and `verified`; every route carries a provenance
list and a low-data-confidence warning when needed.

```bash
python scripts/build_route_graph.py
python scripts/build_route_graph.py --check
python -m pytest
```

Full suite after Phase 1: `100` tests.

### 4.8c Trip intent and ranking Phase 2

Phase 2 added deterministic natural-language trip parsing and explainable
ranking on top of the Phase 1 graph. No external LLM or inference API is used.
`backend/trip_intent.py` understands `from X to Y`, `X se Y`, `how to reach Y
from X`, `via` stops, cheap/fast/direct/comfort wording, family/senior/budget
profiles, and avoid/prefer phrases for train, bus, auto, rickshaw, cab, taxi,
and walking.

```json
{
  "query": "cheapest family route from Hatkangale to Tirupati avoiding buses"
}
```

The endpoint can now take only `query`, or the existing `origin` plus
`destination`, with optional `preference`, `avoid_modes`, `require_modes`,
`via`, `traveler_profile`, and `limit`. Structured values override parsed ones
when supplied. The response adds `intent` with the understood places and
filters, `filters` with the active constraints, and `rankReasons` on each route.

Ranking is profile-aware: family routes favour comfort and fewer changes,
senior routes favour reliability and easy transfers, and budget routes put more
weight on fare. Filters remove routes using avoided modes, require at least one
preferred mode, and require all `via` places on the path.

The UI now has a smart-query field, traveler profile chips, avoid-mode chips,
a parsed-intent summary, and a "Why it was ranked here" panel. Full suite after
Phase 2: `109` tests.

### 4.8d Feedback and local ranker Phase 3

Phase 3 added a feedback loop and a locally trained route ranker. Feedback is
stored append-only at `~/.abhiai/feedback/routes.jsonl` (override with
`ABHIAI_ROUTE_FEEDBACK`). The UI sends "Worked well" or "Not ideal" for the
selected route; `POST /route_feedback` regenerates the plan, snapshots features
for every alternative, and saves the selected/rejected choices with the rating
and outcome.

`backend/ranker.py` extracts features such as duration, log fare, transfers,
comfort, reliability, mode flags, preference interactions, and traveler-profile
interactions. `scripts/train_route_ranker.py` trains a small pairwise logistic
ranker with NumPy from real feedback plus deterministic policy demonstrations.
This is our own locally trained model; it uses no pretrained LLM weights and no
external inference.

```bash
python scripts/train_route_ranker.py
ABHIAI_RANKER_ENABLED=1 .venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

The shipped warm-start used `752` pairs (`0` real feedback records at training
time) and reached pairwise validation accuracy `0.9381`. A `/plan_trip` response
includes `ranker` status; active routes expose `learnedDelta` and an explanation
in `rankReasons`. The learned adjustment is clipped to +/-1.5 points so it
refines the explainable base ranking instead of overriding a clear user
preference. Ranker weights live in `data/ranker/weights.json`; override the
file with `ABHIAI_RANKER_PATH`. The ranker is off by default in tests and can be
enabled per service process with `ABHIAI_RANKER_ENABLED=1`.

Full suite after Phase 3: `115` tests.

### 4.8e Source freshness Phase 4

Phase 4 added a source-adapter framework and cached reachability/freshness
checks without API keys. `data/routes/sources.json` now declares `check_mode`
and `freshness_days` for each source. `backend/route_sources.py` supports an
`http_head_get` adapter that makes a HEAD request, falls back to a GET for
restricted servers, and stores only status metadata; response bodies are never
cached or redistributed. Offline estimates use `check_mode: "none"`.

```bash
python scripts/check_route_sources.py
python scripts/check_route_sources.py --offline
ABHIAI_ROUTE_SOURCES_STATUS=/path/to/status.json python scripts/check_route_sources.py
```

The cache defaults to `~/.abhiai/route_sources/status.json` and can be
overridden with `ABHIAI_ROUTE_SOURCES_STATUS`. `GET /route_sources/status`
reports each source as `fresh`, `stale`, `unreachable`, `blocked`,
`not_checkable`, or `unknown`. `/plan_trip` includes `sourceChecks` globally,
`sourceCheck` per leg, and `sourceFreshness` per route; stale or unreachable
sources also add a route warning. Checks confirm URL reachability only. They do
not confirm live schedules, fares, safety, or data accuracy.

Full suite after Phase 4: `121` tests.

### 4.8f Licensed export overlays Phase 5

Phase 5 added freshness-aware merging for local, redistributable schedule/fare exports.
No scraping, API keys, IRCTC/RedBus/Google Maps access, or response-body storage
is involved. Overlays are JSON files placed in
`~/.abhiai/route_sources/overlays` (override with `ABHIAI_ROUTE_OVERLAY_DIR`).
Each overlay declares `sourceId`, matching `license`, `redistributable`,
`exportedAt`, and edge-scoped `records`. Validation rejects unknown edge ids,
mismatched license/redistributable flags, impossible values, stale exports, and
template files.

```bash
python scripts/check_route_overlays.py
python scripts/check_route_overlays.py --make-template curated_estimate --limit 5
python scripts/check_route_overlays.py --dir /path/to/overlays
```

Fresh overlays change indicative leg duration, fare, frequency, confidence, and
note values in `/plan_trip`; the response includes `overlays`, `overlayApplied`,
`overlayAdjustments`, and `overlaySources`. `GET /route_overlays/status` reports
per-file state (`applied`, `stale`, `invalid`, `template`, `empty`, `none`) and
active record counts. Templates are generated from current graph values and are
never applied until edited and renamed by the user.

Full suite after Phase 5: `147` tests.

### 4.8g Delivery hardening

The final pass removed visible citation markers from search replies, loaded local
checkpoints with `weights_only=True`, made `127.0.0.1` the default API bind
address, removed the keyed Tavily provider path, rejected non-redistributable
overlays, validated ranker statistics, recomputed route confidence after
overlays, and aligned UI/docs naming with AbhiAI. Searches remain extractive
with source metadata available only in API JSON.

A second review pass bounded math exponents, hardened chat prompt tokenisation,
fixed feedback replay with route filters, added cross-source overlay checks and
feedback file locking, and made the UI safer with request cancellation, guarded
storage, clipboard fallback, mobile sidebar focus handling, and live loading
announcements.

---

## 5. Quick start

### 5.1 Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# CPU-only PyTorch (recommended when there is no NVIDIA GPU):
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On this machine the venv lives at `~/.venvs/abhiai` and is linked as `.venv`
because the OneDrive mount is slow.

### 5.2 Build data

```bash
# Original seed corpus (written for this project)
python scripts/build_seed_corpus.py

# Optional: attributed Wikipedia corpus (CC BY-SA 4.0)
python scripts/fetch_wikipedia.py --max-articles 120 --max-chars 20000

# Original instruction-tuning examples
python scripts/build_sft_data.py

# Small-talk data (requires the cached DailyDialog files or --no-dailydialog)
python scripts/build_smalltalk_data.py --replay-ratio 0.1

# Technical SFT v3: concept bank + small-talk replay + fixed eval set
python scripts/build_technical_sft.py

# Compare a checkpoint against the fixed chat evaluation set
python scripts/evaluate_chat.py --checkpoint ~/.abhiai/checkpoints/sft/ckpt_final.pt
```

### 5.3 Train the tokenizer

```bash
python scripts/train_tokenizer.py --config configs/model_config.yaml
```

### 5.4 Verify with the tiny pipeline first

```bash
python scripts/tiny_smoke.py --steps 10
```

This trains a 147K-parameter model for a few steps on a synthetic corpus and
checks tokenizer -> data -> training -> checkpoint -> generation.

### 5.5 Full real-corpus pretraining

```bash
python scripts/train_model.py --max-steps 2000 --batch-size 4 --device cpu
```

If the run is interrupted, continue from the latest checkpoint:

```bash
python scripts/train_model.py --max-steps 2000 --batch-size 4 --device cpu --resume
```

Checkpoints are written to `~/.abhiai/checkpoints/`:

```text
ckpt_latest.pt   last evaluation checkpoint, used by --resume
ckpt_best.pt     best validation loss seen so far
ckpt_final.pt    final step
```

The full run took ~2.6 hours on the CPU described above. A 20-step run is
still useful as a quick pipeline check, but it is not a trained model.

### 5.5b Continued pretraining on the larger v2 corpus (CPU-safe)

The first run overfit: 334K unique tokens trained for 24.5 epochs drove the
train loss to 3.80 while validation stayed near 5.16. The v2 path adds a
larger, technical corpus without changing the tokenizer or architecture, so
training can continue from `ckpt_final.pt`.

```bash
# Download the WikiText-103 Parquet shards once (CC BY-SA, ~300 MB):
#   ~/.abhiai/data/raw_wikitext/train-00000.parquet
#   ~/.abhiai/data/raw_wikitext/train-00001.parquet
# Source: https://huggingface.co/datasets/Salesforce/wikitext

# Keep only technical paragraphs (whole-term matching, low memory):
python scripts/build_wikitext_corpus.py \
  --out-dir ~/.abhiai/data/raw_extra/wikitext_tech \
  --min-hits 1 \
  --overwrite

# Tokenize with the existing tokenizer so the checkpoint stays valid:
python -m training.prepare_data \
  --config configs/continue_v2.yaml \
  --extra-raw-dir ~/.abhiai/data/raw_extra/wikitext_tech \
  --processed-dir ~/.abhiai/data/processed_v2 \
  --tokenizer ~/.abhiai/data/processed/tokenizer.json \
  --train-split 0.95
cp ~/.abhiai/data/processed/tokenizer.json ~/.abhiai/data/processed_v2/

# Continue training at low priority, leaving CPU headroom:
ABHIAI_THREADS=6 scripts/safe_train.sh -m training.pretrain \
  --config configs/continue_v2.yaml \
  --data-dir ~/.abhiai/data/processed_v2 \
  --out-dir ~/.abhiai/checkpoints/v2 \
  --init-from ~/.abhiai/checkpoints/ckpt_final.pt \
  --max-steps 2000
```

`scripts/safe_train.sh` caps BLAS/OpenMP threads to `ABHIAI_THREADS`
(default 6 of 8), runs at `nice -n 19`, and uses best-effort low I/O
priority. Checkpoints are written to `~/.abhiai/checkpoints/v2` every 100
steps, so the run can be interrupted and resumed with `--resume`. To run a
bounded chunk while keeping the full LR schedule, add
`--resume --max-steps 2000 --stop-at-step 1500`; repeat with the next stop
step. This run reached validation loss 4.66 (best at step 1,900).

### 5.5c Larger v3 corpus experiment (not deployed)

The v3 experiment expanded the corpus to 12.88M train tokens by adding a
35M-character general WikiText sample to the technical paragraphs. Training
continued from `~/.abhiai/checkpoints/v2/ckpt_best.pt` for 2,000 steps at a
lower learning rate (`1.5e-4`). Validation loss reached 4.47 (step 1,300),
versus 4.76 for the v2 checkpoint on the same v3 validation set, but SFT
quality regressed.

```bash
# Build a spread-out general WikiText sample in addition to the technical set.
python scripts/build_wikitext_corpus.py \
  --out-dir ~/.abhiai/data/raw_extra/wikitext_general \
  --max-chars 35000000 \
  --min-chars 200 \
  --stride 5 \
  --general \
  --overwrite

python -m training.prepare_data \
  --config configs/continue_v3.yaml \
  --extra-raw-dir ~/.abhiai/data/raw_extra/wikitext_tech_v3 \
  --extra-raw-dir ~/.abhiai/data/raw_extra/wikitext_general \
  --processed-dir ~/.abhiai/data/processed_v3 \
  --tokenizer ~/.abhiai/data/processed/tokenizer.json \
  --train-split 0.95
cp ~/.abhiai/data/processed/tokenizer.json ~/.abhiai/data/processed_v3/
```

The v3 SFT run and evaluation were rejected:

```text
v2 SFT (deployed)   overall F1 0.301   unseen technical 0.274
v3 SFT 600 steps    overall F1 0.242   unseen technical 0.320
v3 SFT 200 steps    overall F1 0.175   unseen technical 0.248
```

The v3 base improves held-out technical language modelling, but it dilutes
the small-talk/code behaviour enough that the 600-step SFT loses more than it
gains. The current v2 SFT checkpoint remains deployed. The v3 artifacts are
kept under `~/.abhiai/checkpoints/v3/` for comparison.

### 5.5d Natural-answer SFT experiment (not deployed)

A natural-answer dataset was generated to teach conversational phrasing,
clarification, honest uncertainty, explained code examples, and common
everyday questions (identity, live-info limits, general knowledge, study and
work help, writing templates, basic troubleshooting, Hinglish/Marathi, and
translations). It contains 1,993 train examples, 160 validation examples, and
69 fixed evaluation prompts.

```bash
python scripts/build_natural_sft_data.py
ABHIAI_THREADS=6 scripts/safe_train.sh -m training.finetune \
  --config configs/natural_sft.yaml \
  --checkpoint ~/.abhiai/checkpoints/sft/ckpt_final.pt \
  --out-dir ~/.abhiai/checkpoints/natural_sft
```

The 300-step refinement improved the new natural eval from F1 0.189 to 0.274,
but regressed the original fixed eval from 0.301 to 0.273 and produced garbled
raw answers on protected technical topics. It is therefore not deployed. The
curated everyday questions are instead served deterministically by
`backend/common_replies.py`, which gives stable natural answers without
risking the deployed model.

### 5.6 Supervised fine-tuning

```bash
# Build the expanded curated SFT set (54 concepts, 298 train / 38 val):
python scripts/build_sft_data.py

# Fine-tune the v2 base. Validation holds out entire concepts.
ABHIAI_THREADS=6 scripts/safe_train.sh -m training.finetune \
  --config configs/continue_v2.yaml \
  --checkpoint ~/.abhiai/checkpoints/v2/ckpt_best.pt \
  --out-dir ~/.abhiai/checkpoints/v2/sft2
```

The v2 checkpoint used by the app was copied to
`~/.abhiai/checkpoints/sft/`; the previous one is preserved in a timestamped
`sft_old_*` directory. The base checkpoint is copied alongside the SFT output
as `base_pretrained.pt`, so the starting weights are always traceable to our
own pretraining run.

### 5.6a Humor specialist

```bash
# Build the expanded humor SFT data, then train the routed joke specialist:
python scripts/build_humor_sft.py --large
ABHIAI_THREADS=6 scripts/safe_train.sh -m training.finetune \
  --config configs/humor_large_sft.yaml \
  --checkpoint ~/.abhiai/checkpoints/sft/ckpt_final.pt \
  --out-dir ~/.abhiai/checkpoints/humor
```

### 5.6b Preference fine-tuning (DPO)

```bash
# Build the full preference set (330 train / 37 val)
python scripts/build_preference_data.py

# Build the smaller style-focused set used by the conservative run
python scripts/build_preference_data.py \
  --output-dir ~/.abhiai/data/processed/preference_style \
  --technical-pairs 40 \
  --chat-pairs 80

# Conservative run: 40 steps, low LR, length-normalised DPO
python -m training.dpo \
  --out-dir ~/.abhiai/checkpoints/dpo_style \
  --train-file ~/.abhiai/data/processed/preference_style/preference_train.jsonl \
  --val-file ~/.abhiai/data/processed/preference_style/preference_val.jsonl \
  --max-steps 40 \
  --batch-size 2 \
  --learning-rate 0.000002 \
  --beta 0.3 \
  --device cpu

# Compare preference metrics and generated samples
python scripts/evaluate_preference.py \
  --checkpoint ~/.abhiai/checkpoints/dpo_style/ckpt_final.pt \
  --eval-file ~/.abhiai/data/processed/preference_style/preference_val.jsonl \
  --show-samples

# Check that technical behaviour did not regress before deploying:
python scripts/evaluate_chat.py \
  --checkpoint ~/.abhiai/checkpoints/dpo_style/ckpt_final.pt

# Optional deployment only after the comparison is acceptable:
ABHIAI_CHECKPOINT=~/.abhiai/checkpoints/dpo_style/ckpt_final.pt \
  .venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

DPO starts from our own SFT checkpoint and never loads external weights. The
base checkpoint is copied to the DPO output directory as `base_sft.pt`.
`ckpt_best.pt` uses held-out preference loss; `ckpt_final.pt` is the final
step. The current 5.31M model is small enough that aggressive DPO can forget
technical answers, so evaluate both preference margin and `evaluate_chat.py`
before changing the deployed checkpoint.

### 5.7 Generate locally

```bash
python scripts/run_local.py --prompt "What is polymorphism in Java?"
```

`run_local.py` automatically prefers the SFT checkpoint when it exists.

### 5.8 Parameter report

```bash
python scripts/param_report.py
python scripts/param_report.py --config configs/tiny_config.yaml
```

### 5.9 Tests

```bash
python -m pytest
```

### 5.10 Run the backend

```bash
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The app's own `python -m backend.app` entry point also defaults to
`127.0.0.1`. Use `ABHIAI_HOST=0.0.0.0` only on a trusted LAN; the API is
unauthenticated and intended for local use. Open
`http://localhost:8000/docs` for the OpenAPI page. The service automatically
prefers `~/.abhiai/checkpoints/sft/ckpt_final.pt`, then the SFT best checkpoint,
then the base checkpoints. Override it with
`ABHIAI_CHECKPOINT=/path/to/ckpt.pt` and the device with `ABHIAI_DEVICE=cpu`.
Search defaults to `ABHIAI_SEARCH_PROVIDER=auto`, uses keyless Tavily plus
Wikipedia, and can be set to `off` to restore refusal-only behaviour.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Loaded checkpoint, device, and stage |
| `GET` | `/model/info` | Architecture, parameter count, training history |
| `GET` | `/training/status` | Pretraining and SFT status/metrics |
| `POST` | `/chat` | Generate a reply from the local model |
| `POST` | `/plan_trip` | Build ranked India door-to-door route alternatives |
| `POST` | `/route_feedback` | Save route choice feedback for local ranker training |
| `GET` | `/route_feedback/stats` | Count stored route feedback by outcome/rating |
| `GET` | `/route_sources/status` | Cached route source reachability and freshness summary |
| `GET` | `/route_overlays/status` | Local licensed overlay validation and active record summary |

Example:

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What is a stack?","max_new_tokens":80}'

curl -s -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"who is the prime minister of india?","use_search":true}'

curl -s -X POST http://localhost:8000/plan_trip \
  -H 'Content-Type: application/json' \
  -d '{"origin":"Hatkangale","destination":"Tirupati","preference":"fastest"}'

curl -s -X POST http://localhost:8000/plan_trip \
  -H 'Content-Type: application/json' \
  -d '{"query":"cheapest family route from Hatkangale to Tirupati avoiding buses"}'

curl -s -X POST http://localhost:8000/route_feedback \
  -H 'Content-Type: application/json' \
  -d '{"origin":"Hatkangale","destination":"Tirupati","selected_route_id":"ROUTE_ID","rating":5,"outcome":"completed"}'

curl -s http://localhost:8000/route_feedback/stats

curl -s http://localhost:8000/route_sources/status

curl -s http://localhost:8000/route_overlays/status
```

### 5.11 Run the frontend

Development mode uses Vite's proxy to the backend:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend opens on the animated India route
planner with smart query, traveler profile, avoid-mode controls, route feedback
buttons, source-freshness and local-overlay badges, plus a sidebar switch back
to the chat interface. Chat
features include Markdown and code rendering with copy buttons, dark/light themes,
fixed best-known generation defaults, a local chat-history sidebar with
rename/delete, and a temporary "Ghost Chat" button in the top-right header that
is never written to browser storage. Vite proxies
`/api/*` to `http://127.0.0.1:8000/*`; keep the backend bound to `0.0.0.0` as
shown above so the Windows-side Vite process can reach it.

Production mode builds static files that the backend serves at `/`:

```bash
cd frontend
npm run build
cd ..
.venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000`. This machine uses Windows Node `v22.14.0`
and npm `10.9.2`; the Vite build was verified with `npm run build`.

---

## 6. Project structure

```text
AbhiAI/
├── model/
│   ├── config.py              # typed YAML configuration + device resolution
│   ├── paths.py               # external runtime storage (~/.abhiai)
│   ├── tokenizer.py           # byte-level BPE, trained from scratch
│   ├── embeddings.py          # token + positional embeddings
│   ├── attention.py           # causal multi-head self-attention
│   ├── transformer_block.py   # pre-LN block + MLP
│   ├── gpt.py                 # full GPT model + checkpoints
│   └── generate.py            # temperature/top-k/top-p sampling
├── training/
│   ├── prepare_data.py        # streaming cleaning, dedup, split, tokenization
│   ├── dataset.py             # memmap pretraining + masked SFT datasets
│   ├── utils.py               # schedules, metrics, checkpoint helpers
│   ├── pretrain.py            # pretraining loop
│   ├── finetune.py            # supervised fine-tuning loop
│   ├── preference.py          # preference dataset + DPO loss/eval
│   ├── dpo.py                 # direct preference optimisation loop
│   └── evaluate.py            # loss, perplexity, samples
├── data/
│   ├── raw/                   # source corpus (seed + Wikipedia)
│   ├── jokes.json             # curated joke bank + optional fallback tags
│   ├── joke_wordlist.txt      # common words for generated-joke checks
│   ├── technical_scope.txt    # known CS phrases for answerability checks
│   ├── routes/                # source/provenance/compiled route graph
│   ├── ranker/                # locally trained route ranker weights
│   └── README.md              # sources, licenses, storage
├── configs/
│   ├── model_config.yaml      # main CPU-friendly configuration
│   ├── tiny_config.yaml       # pipeline smoke-test configuration
│   ├── humor_sft.yaml         # humor v1
│   ├── humor_curated_sft.yaml # humor v2
│   ├── humor_coherent_sft.yaml # humor v3
│   ├── humor_large_sft.yaml   # humor v4 (deployed specialist)
│   ├── continue_v2.yaml       # v2 continued pretraining
│   ├── continue_v3.yaml       # v3 expanded-corpus experiment
│   ├── continue_v3_sft200.yaml # v3 short-SFT experiment
│   └── natural_sft.yaml      # natural-answer SFT experiment
├── scripts/
│   ├── fetch_wikipedia.py
│   ├── build_seed_corpus.py
│   ├── build_wikitext_corpus.py # technical/general WikiText corpus builder
│   ├── build_sft_data.py
│   ├── build_smalltalk_data.py
│   ├── build_technical_sft.py
│   ├── build_natural_sft_data.py # natural/common-answer SFT builder
│   ├── common_questions.py    # everyday Q&A bank for SFT and backend replies
│   ├── build_humor_sft.py     # humor SFT/eval dataset builder
│   ├── build_preference_data.py # chosen/rejected preference pairs
│   ├── evaluate_preference.py # DPO preference margin/accuracy
│   ├── humor_jokes.py         # curated + generated joke corpora
│   ├── evaluate_chat.py
│   ├── evaluate_humor.py      # joke format/copy/overlap metrics
│   ├── make_tiny_corpus.py
│   ├── train_tokenizer.py
│   ├── train_model.py
│   ├── tiny_smoke.py
│   ├── run_local.py
│   ├── build_route_graph.py   # route graph compiler/validator
│   ├── train_route_ranker.py  # local pairwise ranker training
│   ├── check_route_sources.py # cached route source reachability checks
│   ├── check_route_overlays.py # local overlay validation + templates
│   └── param_report.py
├── backend/
│   ├── app.py                 # FastAPI routes, CORS, static frontend serving
│   ├── service.py             # local generation + scope/search routing
│   ├── common_replies.py      # deterministic everyday question replies
│   ├── scope.py               # answerability check + out-of-scope refusal
│   ├── replies.py             # deterministic small talk, code snippets, follow-ups
│   ├── websearch.py           # Wikipedia/Tavily search providers
│   ├── retrieval.py           # query building, ranking, hidden source metadata
│   ├── jokes.py               # joke intent, topic matching, optional bank
│   ├── joke_quality.py        # joke reranking heuristics
│   ├── feedback.py            # append-only joke feedback log
│   ├── route_feedback.py      # append-only route choice feedback
│   ├── ranker.py              # local route ranker features/loading
│   ├── route_graph.py         # loads compiled route graph/provenance
│   ├── route_sources.py       # source adapters + freshness cache
│   ├── route_overlays.py      # licensed local export validation + merge
│   ├── trip_intent.py         # deterministic natural-language trip parser
│   ├── trip_planner.py        # multi-leg planner + explainable ranking
│   └── schemas.py             # request/response models
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # planner/chat switch, sidebar, chat history
│   │   ├── api.js             # backend client
│   │   ├── main.jsx
│   │   ├── styles.css         # responsive dark/light theme + animations
│   │   └── components/
│   │       ├── CodeBlock.jsx
│   │       ├── Icons.jsx
│   │       ├── MarkdownMessage.jsx
│   │       └── TripPlanner.jsx # route planner UI and animated route cards
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── tests/                     # 147 tests, including retrieval/API, DPO, route graph, intent, ranker, source freshness, and overlay tests
├── docs/
│   └── ARCHITECTURE.md        # mathematical explanations of every component
├── requirements.txt
└── README.md
```

---

## 7. Design choices that keep memory low

1. **Tokenized data is memory-mapped.** `PretrainDataset` and the training
   loop read random windows from `train.bin`/`val.bin` with `np.memmap`
   instead of loading the corpus into RAM.
2. **Preprocessing streams to disk.** `prepare_data.py` writes token ids
   incrementally; it does not build one giant Python list of the whole corpus.
3. **Tokenizer training streams documents.** BPE training counts word types
   and merges; it does not retain the full text in memory.
4. **Gradient accumulation.** The effective batch is
   `batch_size * grad_accum_steps`; the model only holds one micro-batch of
   activations at a time.
5. **Small context and model.** `context=256`, `d_model=256`, 4 layers keeps
   activations and attention matrices small.
6. **Runtime artifacts outside OneDrive.** Avoids sync churn and latency.

---

## 8. Honest limitations

- The model is **not** a useful chatbot yet. It has been pretrained for 2,000
  steps and can produce coherent educational-style text, but it rambles,
  repeats itself, and hallucinates facts.
- It has been SFT-trained for 300 steps and follows the chat format, but its
  answers are garbled and mix unrelated concepts. It is not a reliable tutor.
- The corpus (~1.9 MB) is tiny. A useful educational model needs a much
  larger, cleaner, licensed corpus.
- The SFT set has only 172 examples and is synthetic. It teaches the format
  but not broad, reliable knowledge.
- A 5M-parameter model cannot match modern LLMs. This project is for learning
  and for building an honest independent foundation.
- Wikipedia text is encyclopedic, not conversational. Better instruction data
  is needed to make responses feel like a tutor.
- The backend and frontend are functional, but the UI cannot fix the model's
  limited knowledge or weak reasoning.
- CPU generation is slow for long replies (~1 s for 30 tokens in the check
  above; 150 tokens can take several seconds). CUDA is supported automatically
  by the code if available.
- CPU training is slow (~3.5-5 s/step for the default model).
- Joke generation is original but not reliably funny. At 5.3M parameters the
  model often produces a valid joke shape with a nonsensical punchline.
- Out-of-scope questions are routed by a phrase matcher, not real
  understanding. Unusual technical phrasing can be refused, and a general
  question containing a known technical word can still reach the local model.
- Grounded answers are extractive and depend on the retrieved page. They can
  repeat noisy, incomplete, or outdated snippets, and the keyless Tavily mode is
  experimental and rate-limited.

---

## 9. Roadmap

- **Phase 4-5:** Completed a 2,000-step pretraining run on the current
  licensed corpus. Expanding the corpus remains useful for a stronger model.
- **Phase 6:** Completed loss/perplexity evaluation and sample inspection.
- **Phase 7:** Completed a 300-step SFT run and compared base vs SFT
  generations. More/better instruction data is the next quality improvement.
- **Phase 8:** Completed the FastAPI backend (`/health`, `/chat`,
  `/model/info`, `/training/status`) with local-only weight loading.
- **Phase 9:** Completed the React + Vite chat UI with dark/light mode,
  Markdown, code highlighting, copy buttons, fixed generation defaults, a clear
  "locally trained" label, browser-local chat history, and a temporary
  "Ghost Chat" mode in the top-right header.
- **Phase 10:** Completed backend API tests and a local end-to-end check with
  the built frontend served by the backend. Browser automation can be added
  later.
- **Route planner:** Phases 1-5 are complete. Next is optional UI for importing
  licensed exports and richer provenance diffing before/after overlay merges.
- **Humor quality:** collect labels from `~/.abhiai/feedback/jokes.jsonl`,
  train a joke critic/reranker, replace random subject-reason pairs with
  hand-authored compatible pairs, and evaluate a larger or RAG-assisted model.
- **Answerability and lookup:** Added a phrase-based scope gate plus grounded
  web retrieval with hidden source metadata. Next is a learned answerability classifier,
  better snippet ranking, and source-quality scoring.
- **Later:** RAG over local PDFs, quizzes, study plans, larger models, better
  data.

---

## 10. Strict-rule compliance

- No OpenAI, Gemini, Claude, Groq, or external LLM inference API.
- No pretrained LLM weights.
- The route ranker is a small local pairwise model trained on our own route features and feedback.
- Route source checks use key-free URLs already declared in the registry; response bodies are not stored or redistributed.
- Route overlays are user-supplied, redistributable local exports; reference-only sources are rejected, and no scraping, API keys, or restricted transport data is used.
- The tokenizer is trained on our own corpus.
- The GPT architecture is implemented in this repository with PyTorch.
- The backend loads only local checkpoints; the frontend talks only to the
  local backend.
- Web search retrieves source text only. Tavily's generated answer is disabled
  (`include_answer=false`); source metadata is hidden from the rendered answer.
- Training results above are from actual runs, not fabricated.
- The trained model is not presented as a capable assistant.
