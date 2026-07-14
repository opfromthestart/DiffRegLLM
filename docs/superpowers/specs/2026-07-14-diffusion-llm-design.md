# Diffusion LLM Fine-Tuning Design

## Overview

Fine-tune a pre-trained LLM to operate as a diffusion model over discrete text. Instead of standard autoregressive generation (predict token N+1 from tokens 1..N causally), the model uses full bidirectional attention and performs iterative refinement: it takes a corrupted sequence, corrects all tokens, and predicts one new token — all in a single forward pass. This is applied iteratively to grow text from 1 token to completion, with revision at every step.

## Training Pipeline

Two-stage training:

1. **SFT (Supervised Fine-Tuning):** Train on domain-specific texts (math, code, puzzles) with reasoning traces. For each example, the response is randomly corrupted and the model learns to fix wrong tokens and predict the next.
2. **RL (GRPO):** Reinforcement learning on interactive grid environments. The model starts with minimal information, actively queries the grid to gather data, reasons through contradictions in its own hypotheses, and produces a final verifiable answer. Rewarded on correctness.

## Architecture

### Base Model

Pre-trained causal LLM (target: Llama-3.2-3B or similar ~1-7B range), loaded via HuggingFace `transformers`. PyTorch throughout.

### Modifications

1. **Attention mask:** Replace causal (triangular) mask with full bidirectional (all-ones) mask. Every token attends to every other token.

2. **New token:** Add one `[EXPAND]` token to the tokenizer. This token is appended to the input sequence to signal that the model should predict the next token at that position.

3. **No corruption markers:** The model receives plain tokens — no special markers, no corruption embeddings, no noise channel. Corrupted tokens look identical to clean tokens. The model must learn to detect inconsistency purely from semantic context and decide which tokens to fix.

### Forward Pass

```
Input:  [prompt tokens (clean)] [response[0..k-1] (partially corrupted)] [EXPAND]
Output: [prediction at each position]

Prompt positions:       ignored in loss
Response positions 0..k-1: predict clean response tokens (fix corrupted, copy clean)
EXPAND position:           predict response[k] (the next correct token)
```

Input length = `|prompt| + k + 1` (the +1 is `[EXPAND]`).
Output length matches input length — one prediction per input position.
All positions computed in parallel with full bidirectional attention.

### Inference (Rollout)

```
1. Input = [prompt tokens] [EXPAND]
2. Forward pass → output at all positions
3. Take the token predicted at the [EXPAND] position, append to response
4. If token is [EOS] or max length reached, stop
5. Input = [prompt tokens] [response so far] [EXPAND]
6. Go to 2
```

At each step, the model sees the full prompt + current response + `[EXPAND]`. It may revise earlier tokens in the response (the output at response positions is used to update them) while also predicting the next token.

**Revision strategy during inference:** At each step t, the model outputs logits for all response positions (length t) plus the expansion position. For each existing response position i, the model's predicted token is compared to the current token:
- Apply softmax with temperature τ to output logits at position i.
- If the probability of the current token exceeds threshold θ (e.g., 0.5), keep it.
- Otherwise, sample a replacement from the model's distribution (after softmax).
- As τ decreases, the model acts more greedily (confident tokens stabilize).
- A schedule where τ starts higher (exploration) and anneals lower (exploitation) allows early revisions while stabilizing later tokens.

For the expansion token, always sample from the output distribution to append one new token. This naturally grows the sequence by 1 per step.

## Training Data

### Format

Chat format with prompt (always clean) and response (corrupted during SFT):

```
<|user|>
Solve: 2x + 3 = 7
<|assistant|>
Step 1: Subtract 3 from both sides → 2x = 4
Step 2: Divide both sides by 2 → x = 2
Answer: x = 2
```

All examples must include step-by-step reasoning traces. Direct answers without intermediate reasoning are excluded — short responses provide no room for the diffusion mechanic to add value.

### Corpus

Domain-specific texts with reasoning traces:
- Math problems (step-by-step solutions)
- Code generation (with intermediate reasoning)
- Logical puzzles (with deduction chains)

### Data Sources (Candidate)

- GSM8K (grade school math with reasoning)
- MATH dataset (competition math with solutions)
- Code exercises with explanations
- Synthetic puzzle data with solution traces

## Stage 1: SFT Training

### Corruption Process

Per training example:

1. Extract prompt P (length `p`) and response R (length `L`).
2. Sample corruption ratio `r ~ Uniform(0.1, 0.9)`.
3. Sample prefix length `k ~ Uniform(1, L-1)`.
4. Select `floor(r * k)` token positions uniformly at random from R[0..k-1].
5. Replace each selected position with a random token from the vocabulary (weighted uniform, excluding special tokens).
6. Construct input: `P[0..p-1]` + corrupted `R[0..k-1]` + `[EXPAND]`.
7. Construct target labels: `ignore` for prompt positions, clean `R[0..k-1]` for response positions, `R[k]` for `[EXPAND]` position.

### Loss

Cross-entropy loss over response positions + expansion position. No weighting — the model naturally learns to:
- Fix corrupted tokens (high loss if wrong → strong gradient)
- Copy clean tokens (easy to learn → gradient diminishes)
- Predict next token (driven by expansion position)

Equal loss contribution per position. Prompt positions are masked out.

### Optimization

- Optimizer: AdamW with standard HuggingFace defaults
- Learning rate: cosine schedule, peak ~2e-5
- Batch size: as large as GPU memory allows (gradient accumulation if needed)
- Mixed precision: bf16
- Max sequence length: 4096 tokens

## Stage 2: GRPO RL

### Environment Design Qualities

All RL environments satisfy these properties:

1. **Grid-based state** — nearly all information lives in a grid (text-encoded). The prompt is 1-2 lines stating the task. The grid IS the problem.

2. **Agent-driven information gathering** — the agent starts with a small, incomplete view of the grid. It must actively decide what to query (e.g., "reveal cell (3,5)", "scan row 2"). Each query has a cost. The agent chooses what information to acquire and in what order.

3. **Self-generated contradictions** — no external twists. The model's own earlier guesses/assumptions are later contradicted by information it chose to reveal. It must notice the inconsistency and revise.

4. **Long reasoning chains** — the solution requires many sequential decisions (what to query, what to infer, what to act on), giving the diffusion mechanic room to detect and fix mid-trajectory errors.

5. **Deterministic verifiable correctness** — a verifier checks the final answer mechanically. Binary reward: right or wrong.

### Environment Catalog

#### Tier 1: Core Deduction Environments

**1. Fog-of-War Minesweeper**
- Grid: N×N, mines hidden. Cells: unrevealed (?), number, or flag.
- Query: "reveal (r,c)" costs 1 point. Revealing a mine = episode failure (or large penalty).
- Contradiction: model builds a belief state ("cell (2,3) safe because 1 at (1,3) is satisfied by (2,4)"), later reveal invalidates the shared assumption, forcing full re-propagation of constraint logic in a local region.
- Verifier: final action is "flag all mines" — exact match against ground truth mine set.
- Length knob: grid size and mine density.

**2. Nonogram (Picross) with Cost-Gated Reveals**
- Grid: row/column clue numbers given upfront, cells hidden. Agent reveals cells to disambiguate.
- Contradiction: nonograms often have local under-determination where multiple fillings satisfy clues locally; agent fills "most likely" pattern, later reveal breaks it, forcing constraint propagation across entire row/column.
- Verifier: exact match against solved grid.
- Clues (not queries) drive most inference; queries only break ties — good for controlling episode length via ambiguity density.

**3. Sudoku with Fog-of-War + Paid Cell Reveals**
- Grid: partially filled Sudoku, but most given-cells are hidden. Agent pays to reveal a "given."
- Contradiction: agent does candidate propagation, commits to a value via elimination, then reveals a given that invalidates the candidate — must backtrack the propagation chain, not just one cell.
- Verifier: exact grid match.
- Strongest for long reasoning chains — Sudoku propagation chains across many cells per revealed fact.

**4. Battleship with Paid Pings**
- Grid: hidden ship placement. Agent pings cells, gets hit/miss/sunk.
- Contradiction: agent commits to a hypothesized ship orientation after 1-2 hits, allocates future queries around that hypothesis, then a miss or "sunk" at unexpected length contradicts the orientation — must discard and re-derive.
- Verifier: submit full ship placement grid, exact match.
- Works best with sparse query budgets (e.g., budget = 1.5× minimum needed), making every query informationally expensive.

**5. Hidden Logic-Grid / Spatial Zebra Puzzle**
- Grid: N×N table of entities × attributes; clues hidden inside grid cells, revealed at a cost ("reveal clue 4").
- Contradiction: classic zebra-puzzle — early clue combos consistent with 2+ assignments, later clue collapses it, forcing table-wide revision (not just one cell).
- Verifier: exact match on filled attribute table.
- Tests "what information to acquire and in what order" — clue ordering is agent-chosen.

**6. Sensor-Grid Pursuit (Submarine Tracking)**
- Grid: hidden trajectory (moving target) over T timesteps on N×N grid. Agent queries "sensor at (r,c) this turn" and gets deterministic distance/contact info.
- Contradiction: agent hypothesizes a trajectory/velocity model from early sparse data, later sensor reads inconsistent with extrapolated path, forcing new hypothesis (e.g., target changed direction, or model was wrong).
- Verifier: submit predicted final position or full path; exact match.
- Contradiction is about a dynamic hypothesis rather than static constraints — more like scientific-hypothesis revision.

#### Tier 2: Creative/Physics Probing Environments

**7. Circuit/Pipe Network Probing**
- Grid: hidden wiring — cells contain wires, junctions, gates (AND/OR/NOT). Some connections invisible. Prompt: "find which output cell fires when you activate input X."
- Query: inject a signal at a chosen cell and observe which cells light up after propagation. Each injection costs.
- Contradiction: agent infers wiring graph from injection #1, injection #2 produces activation pattern inconsistent with that graph, forcing rewrite of inferred adjacency structure — non-local fix since graph edges span the grid.
- Verifier: submit full wiring graph or predicted output for held-out injection pattern.

**8. Pushable-Block / Sokoban Physics Probing**
- Grid: blocks with hidden properties (heavy = immovable, light = pushable, fragile = breaks to reveal underneath, magnetic = pulls neighbors).
- Query: push a block and observe what happens. No "inspect" action exists.
- Contradiction: agent pushes block A, infers "blocks of this appearance are light," later pushes visually-identical block B expecting same behavior, gets different result — must revise type-inference rule (type may depend on position, or hidden counter, not appearance).
- Verifier: final configuration after a sequence, or "get block to target cell" — exact match.

**9. Predator/Prey or NPC-Behavior Inference**
- Grid: other agents (guards, animals) with hidden fixed policies (patrol, chase-if-visible, flee-if-adjacent). Task: reach goal without being caught, or herd creature to target.
- Query: move near the creature and observe its next move. No direct query of "what is this NPC's rule."
- Contradiction: agent hypothesizes "guard patrols clockwise" from two observed moves, plans route around that assumption, guard's third move breaks the pattern (it's actually reactive, not patrolling) — agent must re-infer the rule class entirely, invalidating the whole plan.
- Verifier: deterministic simulation — did agent reach goal without being caught.

**10. Chemistry/Mixing Grid (Reaction Probing)**
- Grid: cells contain unlabeled substances. Task: produce target compound in target cell.
- Query: move substances adjacent and trigger "combine" action; outcome is the only information channel. No "identify substance" action.
- Contradiction: agent infers substance identity from reaction #1 ("A+B→C, so A must be an acid"), later combines A with D expecting acid-base behavior, gets unexpected result, forcing re-classification.
- Verifier: exact match — is the target compound present in the target cell at the end.

**11. Pressure-Plate / Mechanism Causality Grid**
- Grid: plates, doors, levers with hidden wiring (which plate opens which door) — spatially decoupled, no visual connection.
- Query: step on a plate, observe which doors (possibly far away, possibly delayed by N turns) open or close.
- Contradiction: agent infers "plate 1 → door A" from one trial; later different combination reveals plate 1 actually controls door B, door A was opened by a timer — coincidental correlation the agent mistook for causation. Targets spurious-causal-inference specifically.
- Verifier: "reach the goal room" — mechanically checked path validity against true wiring.

**12. Weight/Balance Probing (Hidden Physical Properties)**
- Grid: objects of hidden mass; some mechanic depends on mass (seesaw rows, or "only push objects lighter than current strength").
- Query: attempt push/lift → success/failure signals mass. Optional comparative: put two objects on balance beam → observe tilt direction.
- Contradiction: agent orders objects by inferred weight, later comparison is transitively inconsistent (A>B, B>C, but C>A) — agent misread earlier signal (beam affected by hidden factor like friction). Transitivity violations are mechanically checkable by the model, giving contradiction detection almost for free.
- Verifier: exact final ranking or successful task completion.

**13. Signal-Relay / Robot-Teaching-Robot**
- Grid: passive agents that copy or invert your last move under hidden rules (cell-bound mimics, mirror cells).
- Query: move and watch what the mimic does on next tick.
- Contradiction: agent assumes mimic always inverts, uses it as a tool, mimic doesn't invert in one instance because rule is actually gated by adjacency to a third object — agent must re-derive the conditional rule.
- Verifier: final state of grid, deterministic, exact match.

### RL Protocol

#### Rollout

For each environment instance:

1. Model receives short prompt (1-2 lines) + initial grid state.
2. At each step, model outputs: (a) an action/query, (b) reasoning about what was learned and how it revises prior beliefs.
3. Environment returns new observations, appended to the response.
4. Model's `[EXPAND]`-driven iterative refinement continuously revises earlier reasoning as contradictions surface.
5. Episode ends when model submits final answer or exhausts query budget.

#### Reward

Binary: 1 if the final submitted answer is correct (exact match / verifier pass), 0 otherwise.

#### Prioritized Rollout Order

Implementation priority within Tier 1: Minesweeper → Sudoku → Nonogram → Battleship → Zebra → Sensor-Pursuit.
Implementation priority within Tier 2: Pushable-Block → Pressure-Plate → NPC-Behavior → Weight/Balance → Chemistry → Circuit → Signal-Relay.

Tier 1 environments ship first; Tier 2 environments are added iteratively as the system proves out.

### GRPO Update

For each prompt in a batch:

1. Generate N completions (rollouts).
2. Score each completion with binary reward.
3. Compute normalized advantage within the group: `A_i = (r_i - mean(r)) / (std(r) + epsilon)`.
4. Policy gradient update: maximize `A_i * log(prob of generated tokens)`.
5. Optional KL penalty against reference model (initial SFT checkpoint) to prevent reward hacking.

### RL Training Parameters

- N completions per prompt: 8-16
- Batch of prompts per update: 4-8
- Learning rate: ~1e-6
- Reference model: SFT checkpoint, frozen

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| No corruption markers | Forces model to learn semantic consistency detection rather than pattern-matching markers |
| Bidirectional attention | Enables full-sequence revision; each token can be corrected based on future context |
| Uniform(0.1, 0.9) corruption | Diffusion-like: model must handle everything from nearly-clean to nearly-fully-noised |
| Reasoning traces required | Long sequences with semantic dependencies give the diffusion mechanic room to improve over naive generation |
| Corruption only in response | Prompts represent the problem statement — always clean, never expanded into |
| GRPO over PPO | Simpler, well-tested for reasoning tasks (used in DeepSeek-R1), no value network needed |
| Interactive grid environments | Agent-driven information gathering creates natural self-generated contradictions — the core need for diffusion revision |
| 13 environment types across 2 tiers | Progressive difficulty; Tier 1 deduction environments ship first, Tier 2 physics/probing environments follow |

## Success Criteria

1. **SFT reconstruction:** At 50% corruption, the model correctly identifies (copies or fixes) >80% of response tokens. At 90% corruption, it achieves >50% accuracy (well above random chance of ~1/vocab_size).
2. **Iterative refinement > single-pass:** On held-out math/puzzle test sets, the diffusion inference loop produces higher accuracy than a single forward pass (give prompt, predict full response at once) from the same SFT checkpoint.
3. **RL outperforms SFT:** On Tier 1 environments (Minesweeper, Sudoku, Nonogram), the GRPO-trained model improves over the SFT baseline by at least 10% absolute accuracy.
4. **Self-correction emerges:** The model revises earlier tokens in the response when later context reveals inconsistency — e.g., changing "Step 1: x=3" to "x=2" after Step 2 derives a different answer, despite no explicit corruption markers.
