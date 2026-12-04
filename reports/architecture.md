# A decoder from first principles

For a song with content IDs $x_1,\ldots,x_n$, prepend BOS and append EOS. Given the prefix, the model predicts the next ID, including EOS. Factorization gives $p(x_1,\ldots,x_n,\mathrm{EOS})=\prod_{t=1}^{n+1}p(x_t\mid x_{<t},\mathrm{BOS})$. Finite context truncates that prefix. No example combines tokens from different songs.

| Quantity | Shape | Computation |
|---|---|---|
| Integer inputs | $B\times T$ | One contiguous fragment per row, right-padded |
| Hidden states $X$ | $B\times T\times D$ | Sum learned token and position vectors, then apply dropout |
| $Q,K,V$ | each $B\times H\times T\times d_h$ | One projection to $3D$ features, then split heads, $d_h=D/H$ |
| Attention matrix | $B\times H\times T\times T$ | $A=\mathrm{softmax}(QK^\top/\sqrt{d_h}+M)$ over the key position |
| Head outputs | $B\times H\times T\times d_h$ | Multiply attention weights (after dropout) by $V$ |
| Multi-head output | $B\times T\times D$ | Concatenate heads and project back to $D$ |
| Feed-forward hidden | $B\times T\times 4D$ | Per-position affine layer and GELU |
| Logits | $B\times T\times V_{size}$ | Final layer norm, then vocabulary projection |

The mask $M_{ij}$ equals zero when $j\leq i$ and negative infinity otherwise. The square-root scale controls the variance of the dot product. Softmax normalizes each visible row. Right padding occurs after every valid prefix and its targets carry the loss ignore index. Each block computes $U=X+\mathrm{dropout}(\mathrm{Attn}(\mathrm{LN}(X)))$, then $Y=U+\mathrm{dropout}(W_2\,\mathrm{GELU}(W_1\mathrm{LN}(U)+b_1)+b_2)$. Layer normalization acts on the last dimension of each position. Residual connections carry gradients through depth. Vocabulary projection optionally reuses the input embedding matrix.

For $N$ valid targets, the objective is $-\sum_i\log\mathrm{softmax}(z_i)_{y_i}/N$. Microbatch losses are summed and divided by the update's actual prediction budget. Argmax gives greedy generation. Sampling divides logits by temperature, optionally penalizes previously emitted IDs, then filters by top-k or retained probability mass top-p. The implementation uses a local sampling generator to reproduce a continuation.

With biases in the four attention/MLP projections, two affine layer norms per block, $L$ blocks, context $T$ and vocabulary $V$, the tied model has $VD+TD+L(12D^2+13D)+2D$ trainable parameters. Untying adds $VD$. The pilot with $V=1024$ has **742,528 parameters**, about 11.3 MiB for FP32 weights, gradients and Adam moments. One 204,800-token phase costs approximately 0.91 trillion parameter-related training FLOPs. Attention activations, padding and evaluation add work. The suggested $D=T=256,L=4,V=1024$ model has 3,487,232 parameters. Checkpoints record the exact value for their fitted vocabulary.

The baseline counts Unicode characters and EOS at every context length through order minus one. Its interpolated conditional distribution combines each observed relative-frequency estimate with the shorter history, ending in a normalized distribution over Unicode scalars and EOS. Unseen characters retain finite probability. Its local contexts and direct counts make it a particularly relevant competitor on a small, repetitive collection. [Chen and Goodman, 1996](https://aclanthology.org/P96-1041/)

## Training budgets

| Preset | Parameters at vocabulary size 1,024 | Context | Targets per update | Artist or fine-tuning targets | Broad or matched first-stage targets |
|---|---:|---:|---:|---:|---:|
| CPU | 169,728 | 64 | 256 | 25,600 | 25,600 |
| Pilot | 742,528 | 128 | 1,024 | 204,800 | 204,800 |
| Extended consumer GPU | 3,487,232 | 256 | 4,096 | 2,048,000 | 6,144,000 |
| Cloud GPU | 11,188,224 | 384 | 24,576 | 12,288,000 | 49,152,000 |

With FP32 parameters, gradients and two Adam moments, the four presets require roughly 2.6, 11.3, 53.2 and 170.7 MiB respectively just for those tensors. Device workspace, activations, logits, padded positions and the allocator increase working memory. Full attention stores a score matrix per head, with storage proportional to batch size times the square of context length. The trainer records peak allocated CUDA memory and wall time on the actual device. Gradient accumulation allows a smaller batch to preserve the same supervised-token budget. Each new hardware configuration should first be timed on a short run.

The sampler chooses a training song uniformly with replacement, then chooses a start uniformly among its full-length windows. Short songs contribute all available transitions. Long songs therefore have a lower sampling probability per token, and song edges occur in fewer possible windows than interiors. The final window of an update can be truncated to reach its exact number of supervised targets. Right-padded positions still consume compute. The run summaries record both supervised tokens and dense positions to quantify the residual difference between arms.

Paired seeds determine initial weights. The first stages of the broad and compute-control arms share a sampler seed. The artist-only run and both fine-tuning stages use a second sampler seed derived by adding 1,000,003. This pairs the target exposure sequence across those three runs while allowing the compute control to see fresh windows in its second stage. The trainer also resets dropout randomness at each phase boundary. Fine-tuning loads the parent weights, resets AdamW moments and restarts the learning-rate schedule. Resuming within a phase restores the optimizer, sampler, scaler and PyTorch random states.

For validation or test songs, the first window scores up to an entire context. Subsequent windows score at most half a context and reuse older tokens for conditioning. The last window takes the longest available in-song prefix, up to the context limit. Each content token and EOS contributes exactly once. The nats assigned to EOS enter the document total, and the UTF-8 byte denominator counts only the original content. Generation crops prompts and continuations to the same context length and recomputes logits at each step.
