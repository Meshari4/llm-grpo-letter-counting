# Teaching an LLM to Count: Reinforcement Learning with GRPO

Using **GRPO (Group Relative Policy Optimization)** — the RL technique behind DeepSeek-R1 — to teach a language model step-by-step reasoning for character-level tasks that LLMs inherently struggle with.

<p align="center">
  <img src="https://img.shields.io/badge/Qwen_2.5--3B-Instruct-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/LoRA-Rank_64-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/GRPO-Reinforcement_Learning-blueviolet?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Unsloth-4bit_Quantized-green?style=for-the-badge" />
</p>

---

## The Problem

> *"How many **g**'s are in the word **engage**?"*

Humans answer this trivially. LLMs consistently get it wrong — because they process text as **tokens**, not individual characters. Without decomposition, a model sees `engage` as 1–2 tokens and has no mechanism to inspect individual letters.

**Before training**, the base Qwen 2.5-3B model answers **"1"** (incorrect — the answer is **2**).

**After GRPO training**, the model learns to:
1. Spell the word letter-by-letter
2. Track a running count of the target letter
3. Output a structured answer — and consistently gets it right.

---

## How It Works

### GRPO in a Nutshell

Unlike PPO (which needs a separate critic model), GRPO estimates advantages from **group comparisons**: generate multiple completions for the same prompt, rank them by reward, and optimize the policy toward higher-reward completions. This makes it memory-efficient and practical for single-GPU training.

### Reward Shaping Strategy

Rather than a single sparse reward (right/wrong), five reward functions provide **dense feedback** on intermediate reasoning steps:

```
┌─────────────────────────────────────────────────────────────────┐
│                      REWARD FUNCTIONS                           │
├──────────────────────┬──────────────────────────────────────────┤
│  numbering_reward    │  Correct sequential numbering (1,2,3..) │
│  spelling_reward     │  Accurate letter-by-letter spelling     │
│  counting_reward     │  Correct running count of target letter  │
│  format_reward       │  Proper <reasoning>/<answer> XML tags   │
│  correctness_reward  │  Final answer matches ground truth      │
└──────────────────────┴──────────────────────────────────────────┘
```

This decomposition means the model receives positive signal even when the final answer is wrong — as long as it's improving on intermediate steps. The reward landscape becomes much smoother, making optimization tractable.

---

## Architecture

```
Qwen 2.5-3B-Instruct (4-bit quantized)
    │
    ├── LoRA Adapters (rank 64)
    │     └── Targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
    │
    ├── GRPO Optimizer
    │     ├── 4 generations per prompt (for group advantage estimation)
    │     ├── KL penalty β = 0.0001 (allows significant exploration)
    │     └── Cosine LR schedule with warmup
    │
    └── vLLM Backend (fast inference during generation phase)
```

---

## Example Output (After Training)

```
Question: How many of the letter "g" are there in the word "engage"?

<reasoning>
Counting the number of g's in the word engage
1. e - 0 so far
2. n - 0 so far
3. g - 1 so far
4. a - 1 so far
5. g - 2 so far
6. e - 2 so far

The letter "g" appears 2 times in the word "engage".
</reasoning>
<answer>
2
</answer>
```

---

## Training Configuration

| Parameter | Value | Rationale |
|---|---|---|
| Base model | Qwen 2.5-3B-Instruct | Strong instruction-following baseline |
| Quantization | 4-bit (QLoRA) | Fits on a single T4 GPU (15GB VRAM) |
| LoRA rank | 64 | High capacity for learning new reasoning patterns |
| LoRA alpha | 64 | alpha = rank → effective scaling factor of 1.0 |
| Learning rate | 1e-5 | Conservative for RL stability |
| KL penalty (β) | 0.0001 | Low — allows the model to explore freely |
| Batch size | 16 | Hardware-constrained (T4 GPU) |
| Generations per prompt | 4 | Enough for group advantage estimation |
| Max grad norm | 0.1 | Aggressive clipping prevents RL instabilities |
| Optimizer | AdamW 8-bit | Memory-efficient |
| Training steps | 80 | ~60 min on T4; rewards converge |

---

## Dataset

62 English words (4–8 characters) paired with every unique letter + random negative examples:

| Component | Detail |
|---|---|
| Vocabulary | 62 words across multiple lengths |
| Positive examples | Every unique letter in each word |
| Negative examples | Random letters not in the word (count = 0) |
| Total records | ~350+ (word, letter, count) triples |

---

## Project Structure

```
├── Teaching_LLM_to_Reason_GRPO.ipynb   # Full pipeline: prompting → dataset → rewards → GRPO → eval
├── grpo_saved_lora/                     # Trained LoRA adapter weights
├── training_curves.png                  # Reward progression plots
└── README.md
```

---

## Quick Start

### Prerequisites

```bash
pip install unsloth vllm trl datasets torch
```

> **Hardware:** Requires a GPU with at least 15GB VRAM (T4, A10, L4, or better).

### Run

```bash
jupyter notebook Teaching_LLM_to_Reason_GRPO.ipynb
```

Run all cells sequentially. The base model downloads automatically from HuggingFace.

---

## Key Takeaways

1. **Reward shaping matters more than model size.** Dense intermediate rewards let a 3B model learn a task it couldn't solve at any temperature or prompt configuration.

2. **GRPO is practical.** No critic model, no reward model — just scalar reward functions and group advantage estimation. Fits on a single consumer GPU.

3. **LoRA preserves general knowledge.** The catastrophic forgetting check confirms the model still answers general knowledge questions correctly after RL fine-tuning.

4. **Start small, then scale.** The 5-step sanity check → 80-step full training workflow catches bugs early and estimates time-to-completion before committing GPU hours.

---

## Future Improvements

- Expand vocabulary to longer words (9–15 characters) to test generalization
- Add more diverse character-level tasks (anagram detection, palindrome checking)
- Experiment with curriculum learning — start with short words, progressively increase difficulty
- Compare GRPO against PPO and DPO on the same task
- Evaluate on completely held-out words to measure true generalization vs. memorization

---

## References

- [GRPO Paper — DeepSeekMath (Shao et al., 2024)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1 Technical Report](https://arxiv.org/abs/2501.12948)
- [Unsloth — Memory-Efficient Fine-Tuning](https://github.com/unslothai/unsloth)
- [TRL — Transformer Reinforcement Learning](https://github.com/huggingface/trl)
- [LoRA (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)

---

## Tech Stack

- **Unsloth** — 4-bit quantization and LoRA adapter management
- **vLLM** — fast inference for generation during GRPO training
- **TRL (HuggingFace)** — GRPOTrainer implementation
- **PyTorch** — underlying framework
- **HuggingFace Datasets** — dataset construction

---

## License

This project is open source and available under the [MIT License](LICENSE).
