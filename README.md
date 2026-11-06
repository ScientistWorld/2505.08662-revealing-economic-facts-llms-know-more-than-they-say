# Revealing economic facts: LLMs know more than they say

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.08662"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.08662-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.08662](https://arxiv.org/abs/2505.08662) |
|:---|:---|
| **Domain** | Economic measurement / language model representations |
| **TL;DR** | The paper uses LLM hidden states to infer regional and firm-level |

## Summary

The paper asks whether open-source LLMs encode useful economic facts about
counties, regions, and listed firms beyond what they directly state in text. Its
main method extracts last-token hidden states from completion prompts and trains
regularized linear probes for numeric variables. Across several public economic
datasets, these probes often beat parsed text completions, especially on less
familiar statistics. The reproduction implements this LME pipeline on a compact
public US-county benchmark.

## Problem

Can open-weight language models be used to estimate missing or hard-to-access
economic statistics for named entities such as counties, regions, and firms?
The task is to infer numeric values for entity-variable-year triples and compare
the estimates with observed public statistics.

## The paper's method

The paper shows that hidden states of open-source LLM prompts contain economic
and financial information that is not fully revealed in the models' direct text
answers.

## Key results of the paper

- Paper US-county mean Spearman: 0.692 for LME versus 0.531 for text output.
- The reproduced benchmark preserves grouped-by-state evaluation and direct

## Run it

```bash
pip install sciworld
sw research 2505.08662 --mode innovate --agent claude-code
sw evaluate 2505.08662
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

