# Semantic-Similarity Rating (SSR)

A Python package implementing the Semantic-Similarity Rating methodology for converting LLM textual responses to Likert scale probability distributions using semantic similarity against reference statements.

## Overview

The SSR methodology addresses the challenge of mapping rich textual responses from Large Language Models (LLMs) to structured Likert scale ratings. Instead of forcing a single numerical rating, SSR preserves the inherent uncertainty and nuance in textual responses by generating probability distributions over all possible Likert scale points.

This package provides a distilled, reusable implementation of the SSR methodology described in the paper "Measuring Synthetic Consumer Purchase Intent Using Semantic-Similarity Ratings" (2025).

## Installation

### Local Development
To install this package locally for development, run:
```bash
pip install -e .
```

### From GitHub Repository
To install this package into your own project from GitHub, run:
```bash
pip install git+https://github.com/pymc-labs/semantic-similarity-rating.git
```

## Quick Start

```python
import polars as po
import numpy as np
from semantic_similarity_rating import ResponseRater

# Create example reference sentences dataframe
reference_set_1 = [
    "Strongly disagree",
    "Disagree",
    "Neutral",
    "Agree",
    "Strongly agree",
]
reference_set_2 = [
    "Disagree a lot",
    "Kinda disagree",
    "Don't know",
    "Kinda agree",
    "Agree a lot",
]
df = po.DataFrame(
    {
        "id": ["set1"] * 5 + ["set2"] * 5,
        "int_response": [1, 2, 3, 4, 5] * 2,
        "sentence": reference_set_1 + reference_set_2,
    }
)

# Initialize rater
rater = ResponseRater(df)

# Create some example synthetic consumer responses
llm_responses = ["I totally agree", "Not sure about this", "Completely disagree"]

# Get PMFs for synthetic consumer responses
pmfs = rater.get_response_pmfs(
    reference_set_id="set1",      # Reference set to score against, or "mean"
    llm_responses=llm_responses,  # List of LLM responses to score
    temperature=1.0,              # Temperature for scaling the PMF
    epsilon=0.0,                  # Small regularization parameter to prevent division by zero and add smoothing
)

# Get survey response PMF
survey_pmf = rater.get_survey_response_pmf(pmfs)

print(survey_pmf)
```

## Score probabilities from decision models

If your model returns a probability for each level of a score question, use one set's reference sentences as the levels, from lowest to highest, and ask which sentence the respondent would most likely say in reply to the survey question. Present each reference set separately.

Decision model scoring passes a model's probabilities through the SSR anchor kernel. The model does not write a free-text reply, so no reply is embedded. The paper validated SSR on free-text replies against human ratings and did not test decision model scoring.

For one set, each row of `get_anchor_kernel` is the PMF that SSR would give the corresponding sentence as a free-text response. `get_score_pmfs` weights those rows by the model's probabilities. With `"mean"`, it averages the resulting PMFs across sets. Temperature scaling happens once at the end.

These examples use the `rater` from the quick start. Each row represents one response, and the columns must follow the set's `int_response` order, lowest first. Use the same row order across sets.

```python
probs_1 = np.array([[0.05, 0.10, 0.15, 0.40, 0.30]])
probs_2 = np.array([[0.05, 0.10, 0.10, 0.50, 0.25]])
pmfs = rater.get_score_pmfs("set1", probs_1)

# Average over all reference sets, with one array per set.
pmfs = rater.get_score_pmfs("mean", {"set1": probs_1, "set2": probs_2})
```

To have the rater call your model, implement the `DecisionModel` protocol. The rater calls `score_probabilities(contexts, levels)` once per reference set. Return one row per context, in the order given, and one probability per level, in the order the levels were sent, from lowest to highest. Each row must sum to one. The package cannot detect a different order, and the scores will be wrong if the order changes.

This simple baseline gives every level equal probability.

```python
class UniformModel:
    def score_probabilities(self, contexts, levels):
        return np.full((len(contexts), len(levels)), 1 / len(levels))

contexts = [{"respondent": "A frequent buyer"}, {"respondent": "A first-time buyer"}]
pmfs = rater.get_decision_model_pmfs("mean", contexts, UniformModel())
```

The [Gemini API example](examples/gemini_decision_model.py) makes one request per context per reference set. Your own adapter controls request grouping and concurrency.

If a provider can score multiple questions separately over shared input, you can collect all products for one respondent in one request. For example, eight products and six reference sets require 48 score questions. Arrange the answers into six arrays, one per set, with a row per respondent–product pair in the same order. Pass the arrays to `get_score_pmfs("mean", probabilities_by_set)`. Even when questions cannot see each other's answers, showing other products in the shared input can change ratings.

## Methodology

The ESR methodology works by:
1. Defining reference statements for each Likert scale point
2. Computing cosine similarities between LLM response embeddings and reference statement embeddings
3. Converting similarities to probability distributions using minimum similarity subtraction and normalization
4. Optionally applying temperature scaling for distribution control

## Core Components

- `ResponseRater`: Main class implementing the SSR methodology
- `get_response_pmfs()`: Convert LLM response embeddings to PMFs using specified reference set

## Citation

```
Maier, B. F., Aslak, U., Fiaschi, L., Pappas, K., Wiecki, T. (2025). Measuring Synthetic Consumer Purchase Intent Using Embeddings-Similarity Ratings.
```

## License

MIT License
