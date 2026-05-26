# Overview

- **Paper ID:** 2505.08662
- **Title:** Revealing economic facts: LLMs know more than they say
- **Domain:** Economic measurement / language model representations
- **TL;DR:** The paper uses LLM hidden states to infer regional and firm-level
  statistics more accurately than direct numeric generations.

## Short Summary

The paper asks whether open-source LLMs encode useful economic facts about
counties, regions, and listed firms beyond what they directly state in text. Its
main method extracts last-token hidden states from completion prompts and trains
regularized linear probes for numeric variables. Across several public economic
datasets, these probes often beat parsed text completions, especially on less
familiar statistics. The reproduction implements this LME pipeline on a compact
public US-county benchmark.

## Key Results

- Paper US-county mean Spearman: 0.692 for LME versus 0.531 for text output.
- The reproduced benchmark preserves grouped-by-state evaluation and direct
  text-output comparison.
