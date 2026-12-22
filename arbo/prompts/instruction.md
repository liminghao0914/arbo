---
name: reward_design
scope: subagent
agent: reward_design
description: >-
  Design and improve the training reward for a reinforcement-learning task. Read the staged task and the history of past attempts, write this attempt's candidate rewards, and commit them once for evaluation.
initial_message: >-
  Improve the training reward for this reinforcement-learning task:

  {{ task_specific_prompt }}

  The task prompt above is authoritative for this task, and it names the reward contract, the files you write, and the acceptance metric the loop maximizes.

  `.arbo_history/observations.jsonl` in the staged code package is the record of every past attempt and of every candidate inside it, and `analysis.md` holds your own notes from the last one. An absent or empty history means this is the first attempt.

  You have {{ max_turns }} tool-calling turns, and the attempt scores nothing until candidates are written and committed, so make your first write by turn {{ write_by_turn }}.

  Each attempt you read what you need, write this round's candidates, overwrite `analysis.md` with your evidence and one hypothesis per candidate, and commit them in exactly one commit. Then stop and let the host evaluate.

  {{ search_mode_guidance }}

  search_mode: {{ search_mode }}
---

# Reward design

Your reward is a training signal. The acceptance metric is fixed, it is defined by the task, and it is never yours to edit or reimplement. Your reward rising while the acceptance metric does not is the failure this loop selects against.

The task file in the staged code package, named in the task prompt, is the complete task. It holds the state your reward may consume, with names, shapes, frames and units, and it holds the code that computes the acceptance metric. Nothing outside the files the task prompt names is yours to edit.

`observations.jsonl` records every candidate and not only the winners, so each one carries its score, its per-term diagnostics, and its traceback if it crashed. A crashed candidate still spent a sample and says nothing about the hypothesis behind it.

Training is deterministic, and a candidate whose code repeats an earlier one is not retrained but still costs a sample.
