"""Exercise the Gemini example without sending requests."""

import io
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from examples.gemini_decision_model import DECISIONS_URL, GeminiDecisionModel


def gemini_with_answer(probabilities):
    model = GeminiDecisionModel("Buy it?", api_key="unused")
    answer = {"type": "score", "score": 1.0, "probabilities": probabilities}
    model._decide = Mock(return_value={"answers": {"answer": answer}})
    return model


def test_gemini_preserves_level_order_and_normalizes_rounding():
    model = gemini_with_answer({"2": 0.33, "1": 0.44, "0": 0.22})
    levels = ["low", "middle", "high"]
    assert model.score_probabilities([], levels).shape == (0, 3)
    result = model.score_probabilities([{}], levels)
    np.testing.assert_allclose(result, np.array([[0.22, 0.44, 0.33]]) / 0.99)
    model._decide.assert_called_once()


@pytest.mark.parametrize("value", [-0.5, 0.0, 0.9, np.nan])
def test_gemini_rejects_invalid_probabilities_before_requesting_more(value):
    model = gemini_with_answer({"0": value, "1": value})
    with pytest.raises(ValueError, match="invalid score probabilities"):
        model.score_probabilities([{}, {}], ["low", "high"])
    model._decide.assert_called_once()


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "refusal"},
        {"type": "score", "score": 0.5},
        {"type": "score", "score": 0.0, "probabilities": {"0": 1.0}},
        {"type": "score", "score": 0.0, "probabilities": {"0": 1, "1": 0, "2": 0}},
        {"type": "choice", "choice": "0", "probabilities": {"0": 0.5, "1": 0.5}},
        {"type": "score", "score": 0.0, "probabilities": {"0": True, "1": False}},
    ],
)
def test_gemini_requires_a_score_distribution_over_the_requested_levels(answer):
    model = GeminiDecisionModel("Buy it?", api_key="unused")
    model._decide = Mock(return_value={"answers": {"answer": answer}})
    with pytest.raises(ValueError, match="one probability per level"):
        model.score_probabilities([{}, {}], ["low", "high"])
    model._decide.assert_called_once()


def test_gemini_sends_json_state_and_ordered_criteria():
    context = {"respondent": "Runner", "product": "Shake"}
    model = GeminiDecisionModel("Buy it?", api_key="unused")
    answer = {"type": "score", "score": 0.5, "probabilities": {"1": 0.5, "0": 0.49}}
    response = io.BytesIO(json.dumps({"answers": {"answer": answer}}).encode())
    with patch("urllib.request.urlopen", return_value=response) as send:
        result = model.score_probabilities([context], ["no", "yes"])
    request = send.call_args.args[0]
    assert request.full_url == DECISIONS_URL
    assert request.get_header("X-goog-api-key") == "unused"
    body = json.loads(request.data)
    assert body["model"] == "gemini-decision-2"
    assert json.loads(body["input"]) == {**context, "survey": "Buy it?"}
    assert body["questions"]["answer"]["type"] == "score"
    assert body["questions"]["answer"]["criteria"] == ["no", "yes"]
    np.testing.assert_allclose(result, np.array([[0.49, 0.5]]) / 0.99)
