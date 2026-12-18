# Overview

- **Paper ID:** 2505.08662
- **Title:** Revealing economic facts: LLMs know more than they say
- **Domain:** Economic measurement / language model representations
- **TL;DR:** LLM hidden states hold regional and firm statistics that the
  model's own text answers miss.

## Short Summary

The paper asks whether open-source LLMs encode economic facts about counties,
regions and listed firms beyond what they state in text. It probes the
last-token hidden state of completion prompts with a ridge regression (LME) and
finds that this beats the model's parsed text answers on most statistics,
especially less common ones. This gym reproduces the US-county result with the
paper's main model (Llama 3 8B-Instruct, layer 25, no PCA) on 3,135 counties.
Labels are visible for 31 states and the 20 held-out states (1,559 counties)
are scored.

## Key Results

- Paper, US counties: mean Spearman 0.692 (LME) versus 0.531 (text); business
  establishments 0.69 versus 0.03.
- Gym, held-out states: mean Spearman 0.655 (LME) versus 0.531 (text) over
  nine CORGIS statistics; business establishments 0.459 versus −0.209. LME wins
  on 6 of 9 statistics. Text stays ahead on population, median household
  income and (by 0.004) median home value.
