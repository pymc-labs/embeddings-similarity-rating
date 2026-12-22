"""
Tests for ResponseRater - focused on behavior, not implementation.
"""

import numpy as np
import polars as po
import pytest
from semantic_similarity_rating import ResponseRater

# Test constants
EMBEDDING_DIM = 128
LIKERT_SCALE_SIZE = 5
SAMPLE_TEXTS = ["terrible", "poor", "neutral", "good", "excellent"]
TEST_RESPONSES = ["I love this product", "It's okay I guess", "Completely awful"]


def assert_valid_pmf(pmfs, expected_rows=None):
    """Assert that input is valid probability mass function(s)."""
    if pmfs.ndim == 1:
        pmfs = pmfs.reshape(1, -1)

    if expected_rows is not None:
        assert pmfs.shape[0] == expected_rows, f"Expected {expected_rows} rows"

    assert pmfs.shape[1] == LIKERT_SCALE_SIZE, (
        f"Should have {LIKERT_SCALE_SIZE} columns"
    )

    for i, row in enumerate(pmfs):
        assert np.isclose(row.sum(), 1.0, atol=1e-10), f"Row {i} doesn't sum to 1"
        assert np.all(row >= 0), f"Row {i} has negative probabilities"


def create_test_dataframe(include_embeddings=False, num_sets=1):
    """Create test DataFrame with realistic structure."""
    np.random.seed(42)  # Deterministic for all tests

    data = {
        "id": [],
        "int_response": [],
        "sentence": [],
    }

    if include_embeddings:
        data["embedding"] = []

    for set_id in range(1, num_sets + 1):
        data["id"].extend([f"set{set_id}"] * LIKERT_SCALE_SIZE)
        data["int_response"].extend(range(1, LIKERT_SCALE_SIZE + 1))
        data["sentence"].extend(SAMPLE_TEXTS)

        if include_embeddings:
            embeddings = [
                np.random.randn(EMBEDDING_DIM).tolist()
                for _ in range(LIKERT_SCALE_SIZE)
            ]
            data["embedding"].extend(embeddings)

    return po.DataFrame(data)


class TestResponseRaterCore:
    """Core functionality tests."""

    def test_text_mode_basic_functionality(self):
        """Text mode should produce valid PMFs for text inputs."""
        df = create_test_dataframe()
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        pmfs = rater.get_response_pmfs("set1", TEST_RESPONSES)
        assert_valid_pmf(pmfs, expected_rows=len(TEST_RESPONSES))

    def test_embedding_mode_basic_functionality(self):
        """Embedding mode should produce valid PMFs for embedding inputs."""
        df = create_test_dataframe(include_embeddings=True)
        rater = ResponseRater(df)

        test_embeddings = np.random.randn(len(TEST_RESPONSES), EMBEDDING_DIM)
        pmfs = rater.get_response_pmfs("set1", test_embeddings)
        assert_valid_pmf(pmfs, expected_rows=len(TEST_RESPONSES))

    def test_survey_level_aggregation(self):
        """Survey PMF should aggregate individual responses correctly."""
        df = create_test_dataframe()
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        individual_pmfs = rater.get_response_pmfs("set1", TEST_RESPONSES)
        survey_pmf = rater.get_survey_response_pmf(individual_pmfs)

        assert_valid_pmf(survey_pmf)

        # Convenience method should give same result
        survey_pmf_conv = rater.get_survey_response_pmf_by_reference_set_id(
            "set1", TEST_RESPONSES
        )
        assert np.allclose(survey_pmf, survey_pmf_conv)


class TestResponseRaterBehavior:
    """Test behavioral properties and parameters."""

    def test_temperature_affects_distribution_sharpness(self):
        """Higher temperature should create more uniform distributions."""
        df = create_test_dataframe()
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        response = ["This is great"]
        sharp_pmf = rater.get_response_pmfs("set1", response, temperature=0.1)[0]
        smooth_pmf = rater.get_response_pmfs("set1", response, temperature=5.0)[0]

        # Higher temperature should increase entropy (more uniform)
        sharp_entropy = -np.sum(sharp_pmf * np.log(sharp_pmf + 1e-12))
        smooth_entropy = -np.sum(smooth_pmf * np.log(smooth_pmf + 1e-12))

        assert smooth_entropy > sharp_entropy, (
            "Higher temperature should increase entropy"
        )

    def test_epsilon_affects_results(self):
        """Epsilon regularization should change the output."""
        df = create_test_dataframe()
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        response = ["Test response"]
        pmf_no_eps = rater.get_response_pmfs("set1", response, epsilon=0.0)
        pmf_with_eps = rater.get_response_pmfs("set1", response, epsilon=0.1)

        assert not np.allclose(pmf_no_eps, pmf_with_eps), (
            "Epsilon should change results"
        )
        assert_valid_pmf(pmf_no_eps)
        assert_valid_pmf(pmf_with_eps)

    def test_mean_reference_aggregation(self):
        """Mean reference should work across multiple sets."""
        df = create_test_dataframe(num_sets=2)
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        pmfs = rater.get_response_pmfs("mean", TEST_RESPONSES)
        assert_valid_pmf(pmfs, expected_rows=len(TEST_RESPONSES))


class TestResponseRaterEdgeCases:
    """Edge cases and error conditions."""

    def test_empty_inputs_handled_gracefully(self):
        """Empty response lists should be handled without errors."""
        df = create_test_dataframe()
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        pmfs = rater.get_response_pmfs("set1", [])
        assert pmfs.shape == (0, LIKERT_SCALE_SIZE)

    def test_single_response_works(self):
        """Single responses should work in both modes."""
        # Text mode
        df_text = create_test_dataframe()
        rater_text = ResponseRater(df_text, model_name="all-MiniLM-L6-v2")
        pmf = rater_text.get_response_pmfs("set1", ["single response"])
        assert_valid_pmf(pmf, expected_rows=1)

        # Embedding mode
        df_embed = create_test_dataframe(include_embeddings=True)
        rater_embed = ResponseRater(df_embed)
        embedding = np.random.randn(1, EMBEDDING_DIM)
        pmf = rater_embed.get_response_pmfs("set1", embedding)
        assert_valid_pmf(pmf, expected_rows=1)

    def test_mode_validation(self):
        """Should reject wrong input types for each mode."""
        # Text mode should reject embeddings
        df_text = create_test_dataframe()
        rater_text = ResponseRater(df_text, model_name="all-MiniLM-L6-v2")
        with pytest.raises(ValueError, match="Expected list of text strings"):
            rater_text.get_response_pmfs("set1", np.random.randn(2, EMBEDDING_DIM))

        # Embedding mode should reject text
        df_embed = create_test_dataframe(include_embeddings=True)
        rater_embed = ResponseRater(df_embed)
        with pytest.raises(ValueError, match="Expected numpy array of embeddings"):
            rater_embed.get_response_pmfs("set1", ["text response"])

    def test_invalid_reference_set(self):
        """Should raise clear error for nonexistent reference sets."""
        df = create_test_dataframe()
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        with pytest.raises(KeyError):
            rater.get_response_pmfs("nonexistent", ["test"])


class TestResponseRaterValidation:
    """Input validation tests."""

    def test_incomplete_dataframe_rejected(self):
        """Should reject DataFrames missing required columns."""
        incomplete_df = po.DataFrame(
            {
                "id": ["set1"] * 5,
                "int_response": [1, 2, 3, 4, 5],
                # Missing 'sentence' column
            }
        )

        with pytest.raises(ValueError, match="missing.*sentence"):
            ResponseRater(incomplete_df)

    def test_incomplete_likert_scale_rejected(self):
        """Should reject reference sets with incomplete Likert scales."""
        incomplete_df = po.DataFrame(
            {
                "id": ["set1"] * 4,  # Only 4 responses instead of 5
                "int_response": [1, 2, 3, 4],
                "sentence": SAMPLE_TEXTS[:4],
            }
        )

        with pytest.raises(AssertionError):
            ResponseRater(incomplete_df)


class TestResponseRaterUtilities:
    """Test utility methods and properties."""

    def test_reference_set_access(self):
        """Should provide access to reference sets and sentences."""
        df = create_test_dataframe(num_sets=2)
        rater = ResponseRater(df, model_name="all-MiniLM-L6-v2")

        available_sets = rater.available_reference_sets
        assert "set1" in available_sets
        assert "set2" in available_sets
        assert len(available_sets) == 2

        sentences = rater.get_reference_sentences("set1")
        assert sentences == SAMPLE_TEXTS

    def test_mode_detection(self):
        """Should correctly detect and report operating mode."""
        # Text mode
        df_text = create_test_dataframe()
        rater_text = ResponseRater(df_text, model_name="all-MiniLM-L6-v2")
        info = rater_text.model_info
        assert info["mode"] == "text"
        assert "embedding_dimension" in info

        # Embedding mode
        df_embed = create_test_dataframe(include_embeddings=True)
        rater_embed = ResponseRater(df_embed)
        info = rater_embed.model_info
        assert info["mode"] == "embedding"
        assert info["embedding_dimension"] == EMBEDDING_DIM


class TestScorePmfs:
    """These tests score probabilities over reference sentences through the SSR kernel."""

    def _rater(self, num_sets=1):
        return ResponseRater(
            create_test_dataframe(include_embeddings=True, num_sets=num_sets)
        )

    def _sentence_embeddings(self, set_index=0):
        df = create_test_dataframe(include_embeddings=True, num_sets=set_index + 1)
        rows = df.filter(po.col("id") == f"set{set_index + 1}").sort("int_response")
        return np.array(rows["embedding"].to_list())

    @pytest.mark.parametrize(("temperature", "epsilon"), [(1.0, 0.0), (0.5, 0.01)])
    def test_certain_level_matches_ssr_score_of_that_sentence(
        self, temperature, epsilon
    ):
        """All probability on sentence j gives the PMF SSR gives sentence j as a response."""
        rater = self._rater()
        expected = rater.get_response_pmfs(
            "set1", self._sentence_embeddings(), temperature, epsilon
        )
        certain = rater.get_score_pmfs(
            "set1", np.eye(LIKERT_SCALE_SIZE), temperature, epsilon
        )
        assert np.allclose(certain, expected)
        unscaled = rater.get_response_pmfs(
            "set1", self._sentence_embeddings(), epsilon=epsilon
        )
        assert np.allclose(rater.get_anchor_kernel("set1", epsilon=epsilon), unscaled)

    def test_mean_scales_after_mixing_levels_and_averaging_sets(self):
        rater = self._rater(num_sets=2)
        probs = {"set1": [[0.75, 0.25, 0, 0, 0]], "set2": [[0, 0, 0, 0, 1]]}
        first = rater.get_response_pmfs(
            "set1", self._sentence_embeddings(0), epsilon=0.01
        )
        second = rater.get_response_pmfs(
            "set2", self._sentence_embeddings(1), epsilon=0.01
        )
        mean = (0.75 * first[0] + 0.25 * first[1] + second[4]) / 2
        pmfs = rater.get_score_pmfs("mean", probs, temperature=0.5, epsilon=0.01)
        np.testing.assert_allclose(pmfs[0], mean**2 / (mean**2).sum())

    def test_low_temperature_still_returns_pmfs(self):
        rater = self._rater()
        pmfs = rater.get_score_pmfs("set1", [[0.2] * 5], temperature=0.0001)
        assert_valid_pmf(pmfs, expected_rows=1)

    def test_infinite_temperature_is_uniform_like_response_pmfs(self):
        """One-hot levels with zero epsilon leave zeros in the PMFs before scaling."""
        rater = self._rater(num_sets=2)
        uniform = np.full((LIKERT_SCALE_SIZE, LIKERT_SCALE_SIZE), 0.2)
        responses = self._sentence_embeddings()
        one_hot = np.eye(LIKERT_SCALE_SIZE)
        for set_id, probs in [
            ("set1", one_hot),
            ("mean", {"set1": one_hot, "set2": one_hot}),
        ]:
            expected = rater.get_response_pmfs(set_id, responses, temperature=np.inf)
            pmfs = rater.get_score_pmfs(set_id, probs, temperature=np.inf)
            np.testing.assert_allclose(expected, uniform)
            np.testing.assert_allclose(pmfs, uniform)

    def test_close_float32_anchors_match_direct_and_cached_scoring(self):
        rater = self._rater()
        # Mimic an encoder returning distinct but nearly parallel vectors.
        anchors = np.array([[1, i / 100] for i in range(5)], dtype=np.float32)
        rater.reference_matrices["set1"] = anchors.T
        direct = rater.get_response_pmfs("set1", anchors)
        stats = rater.compute_response_similarities(anchors)
        cached = rater.pmfs_from_similarities("set1", stats)
        certain = rater.get_score_pmfs("set1", np.eye(5))
        np.testing.assert_allclose(direct.sum(axis=1), 1.0, rtol=2e-7)
        np.testing.assert_allclose(cached, direct)
        np.testing.assert_allclose(certain, direct)

    def test_rounded_level_weights_normalize_without_mutating_input(self):
        rater = self._rater()
        probs = np.array([[0.5, 0.5000009, 0, 0, 0]])
        probs.setflags(write=False)
        result = rater.get_score_pmfs("set1", probs)
        np.testing.assert_allclose(result.sum(axis=1), 1.0, rtol=1e-12)
        np.testing.assert_allclose(
            result, (probs / probs.sum()) @ rater.get_anchor_kernel("set1")
        )

    def test_undefined_anchor_kernel_rejected(self):
        df = create_test_dataframe(include_embeddings=True).with_columns(
            po.lit([1.0, 0.0]).alias("embedding")
        )
        with pytest.raises(ValueError, match="set1"):
            ResponseRater(df).get_anchor_kernel("set1")

    @pytest.mark.parametrize("parameter", ["temperature", "epsilon"])
    @pytest.mark.parametrize("value", [-0.1, np.nan])
    def test_invalid_scoring_settings_rejected(self, parameter, value):
        rater = self._rater()
        with pytest.raises(ValueError, match=parameter):
            rater.get_score_pmfs("set1", [[0.2] * 5], **{parameter: value})

    def test_mixed_levels_are_the_weighted_average_of_kernel_rows(self):
        """Split probability gives the probability-weighted mix of the sentences' SSR PMFs."""
        rater = self._rater()
        kernel = rater.get_anchor_kernel("set1")
        probs = np.array([[0.5, 0.0, 0.0, 0.0, 0.5], [0.2] * 5])
        pmfs = rater.get_score_pmfs("set1", probs)
        assert_valid_pmf(pmfs, expected_rows=2)
        assert np.allclose(pmfs[0], (kernel[0] + kernel[4]) / 2)

    def test_mean_averages_every_set(self):
        """'mean' averages the per-set results and needs exactly the rater's sets."""
        rater = self._rater(num_sets=2)
        probs = {"set1": np.eye(LIKERT_SCALE_SIZE), "set2": np.full((5, 5), 0.2)}
        expected = (
            rater.get_score_pmfs("set1", probs["set1"])
            + rater.get_score_pmfs("set2", probs["set2"])
        ) / 2
        assert np.allclose(rater.get_score_pmfs("mean", probs), expected)
        for bad in (
            {"set1": probs["set1"]},
            {**probs, "set3": probs["set1"]},
            {"set1": probs["set1"], "set2": probs["set2"][:2]},
            [probs["set1"], probs["set2"]],
        ):
            with pytest.raises(ValueError):
                rater.get_score_pmfs("mean", bad)

    def test_invalid_score_probabilities_rejected(self):
        """Rows that are not probability distributions, or have the wrong shape, are rejected."""
        rater = self._rater()
        for bad in (
            np.full((1, 5), 0.3),
            np.array([[1.2, -0.2, 0, 0, 0]]),
            np.full((1, 4), 0.25),
            np.full(5, 0.2),
            np.full((1, 5), 0.2 + 1j),
            np.array([[np.nan, 0.25, 0.25, 0.25, 0.25]]),
        ):
            with pytest.raises(ValueError):
                rater.get_score_pmfs("set1", bad)

    def test_decision_model_gets_each_set_and_its_answers_are_scored(self):
        """Any DecisionModel is asked once per set with that set's sentences, and its answer is scored."""
        df = create_test_dataframe(include_embeddings=True, num_sets=2).with_columns(
            po.concat_str([po.col("id"), po.lit(": "), po.col("sentence")]).alias(
                "sentence"
            )
        )
        rater = ResponseRater(df)

        class StubModel:
            def __init__(self):
                self.calls = []
                self.buffer = np.empty((2, LIKERT_SCALE_SIZE))

            def score_probabilities(self, contexts, levels):
                self.calls.append((list(contexts), list(levels)))
                # Reuse the same output buffer for different answers across sets.
                self.buffer.fill(0)
                columns = [0, -1] if levels[0].startswith("set1") else [-1, 0]
                self.buffer[[0, 1], columns] = 1.0
                return self.buffer

        model = StubModel()
        contexts = [{"respondent": "a"}, {"respondent": "b"}]
        # A generator must reach every set, not only the first.
        pmfs = rater.get_decision_model_pmfs(
            "mean", iter(contexts), model, temperature=0.5, epsilon=0.01
        )
        assert [levels for _, levels in model.calls] == [
            rater.get_reference_sentences("set1"),
            rater.get_reference_sentences("set2"),
        ]
        assert all(passed == contexts for passed, _ in model.calls)
        first = np.eye(LIKERT_SCALE_SIZE)[[0, -1]]
        second = first[::-1]
        np.testing.assert_allclose(
            pmfs,
            rater.get_score_pmfs(
                "mean", {"set1": first, "set2": second}, temperature=0.5, epsilon=0.01
            ),
        )
        single = rater.get_decision_model_pmfs("set2", contexts, StubModel())
        np.testing.assert_allclose(single, rater.get_score_pmfs("set2", second))

    def test_decision_model_boundary_is_checked(self):
        """A non-model, or a model returning the wrong number of rows, is rejected."""
        rater = self._rater()

        class ShortModel:
            def score_probabilities(self, contexts, levels):
                contexts.pop()
                return np.full((1, len(levels)), 1 / len(levels))

        with pytest.raises(TypeError):
            rater.get_decision_model_pmfs("set1", ["a", "b"], object())
        with pytest.raises(ValueError):
            rater.get_decision_model_pmfs("set1", ["a", "b"], ShortModel())

    def test_invalid_answer_stops_before_the_next_model_call(self):
        rater = self._rater(num_sets=2)

        class InvalidModel:
            calls = 0

            def score_probabilities(self, contexts, levels):
                self.calls += 1
                return np.zeros((len(contexts), len(levels)))

        model = InvalidModel()
        with pytest.raises(ValueError, match="sum to one"):
            rater.get_decision_model_pmfs("mean", ["a"], model)
        assert model.calls == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
