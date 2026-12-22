"""
Module for rating and analyzing text responses against reference sentences using automatic embedding computation.

This module provides functionality to:
- Automatically compute embeddings for text sentences using sentence-transformers
- Validate reference sentence data structure
- Convert LLM text responses to probability distributions
- Calculate survey response PMFs using different reference sets
- Compare responses against mean or specific reference sets

The module is particularly useful for analyzing Likert scale responses from LLMs
by comparing their text against reference sentence text using semantic embeddings.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import polars as po
from sentence_transformers import SentenceTransformer

from . import compute


def _assert_reference_sentence_dataframe_structure(df, embeddings_column=None):
    """
    Validate the structure of a reference sentence dataframe.

    Parameters
    ----------
    df : polars.DataFrame
        DataFrame containing reference sentences and optionally embeddings
    embeddings_column : str, optional
        Name of the column containing embeddings (if provided)

    Raises
    ------
    ValueError
        If the required columns are missing
    AssertionError
        If the response structure is invalid
    """
    required_cols = ["id", "int_response", "sentence"]
    if embeddings_column:
        required_cols.append(embeddings_column)

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Expected reference-sentence data frame to have columns {required_cols}, "
            f"but missing: {missing_cols}. Available columns: {df.columns}"
        )

    agg = df.group_by("id").agg(po.col("int_response")).sort("id")

    assert "mean" not in agg["id"]
    for i, int_resps in zip(agg["id"], agg["int_response"]):
        assert len(int_resps) == 5
        assert all([i + 1 == r for i, r in enumerate(sorted(int_resps))])


def _validate_temperature(temperature):
    if np.isnan(temperature) or temperature < 0:
        raise ValueError("temperature must be non-negative and not NaN.")


def _validate_epsilon(epsilon):
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and non-negative.")


@runtime_checkable
class DecisionModel(Protocol):
    """
    A DecisionModel returns probabilities over ordered levels.

    Implement ``score_probabilities`` with any model and prompt.
    Each context is whatever your model needs for one respondent, for example a
    respondent profile, a product description and the survey question. The levels
    are one set's reference sentences, from lowest to highest. Ask the model which
    level this respondent's reply would match, for example with a score question
    that uses the levels as its rubric.
    """

    def score_probabilities(
        self, contexts: Sequence[Any], levels: list[str]
    ) -> np.ndarray:
        """
        Return an array of shape ``(len(contexts), len(levels))`` whose rows sum to one.

        Rows must follow the order of ``contexts``, and columns must follow the
        order of ``levels``, from lowest to highest. If your provider returns the
        levels in another order, reorder them first. The package cannot check
        either order.
        """
        ...


class ResponseRater:
    """
    Convert strings into PMFs over similarity with reference sentences.

    Practically, strings may be LLM responses to a survey question, and reference sentences may be
    some textual representations of each step on a Likert scale. In this case, the PMF gives the
    probabilities that each string represents each step on the Likert scale.

    It can work in two modes:

    1. **Embedding mode**: If `df_reference_sentences` contains an "embedding" column,
       it uses those user-supplied embeddings and expects embedding inputs.
    2. **Text mode**: If no "embedding" column is provided, it automatically computes
       embeddings using `sentence-transformers` and expects text inputs.

    Examples
    --------
    **Text mode (automatic embedding computation):**

    >>> import polars as po
    >>> from semantic_similarity_rating import ResponseRater
    >>>
    >>> # Create reference sentences dataframe (no embedding column)
    >>> df = po.DataFrame({
    ...     'id': ['set1'] * 5,
    ...     'int_response': [1, 2, 3, 4, 5],
    ...     'sentence': ['Strongly disagree', 'Disagree', 'Neutral', 'Agree', 'Strongly agree']
    ... })
    >>>
    >>> rater = ResponseRater(df)
    >>> llm_responses = ["I totally agree", "Not sure about this"]  # Text input
    >>> pmfs = rater.get_response_pmfs('set1', llm_responses)

    **Embedding mode (pre-computed embeddings):**

    >>> import numpy as np
    >>> # Create reference sentences with embeddings
    >>> df = po.DataFrame({
    ...     'id': ['set1'] * 5,
    ...     'int_response': [1, 2, 3, 4, 5],
    ...     'sentence': ['Strongly disagree', 'Disagree', 'Neutral', 'Agree', 'Strongly agree'],
    ...     'embedding': [np.random.rand(384).tolist() for _ in range(5)]
    ... })
    >>>
    >>> rater = ResponseRater(df)
    >>> llm_embeddings = np.random.rand(2, 384)  # Embedding input
    >>> pmfs = rater.get_response_pmfs('set1', llm_embeddings)
    """

    def __init__(
        self,
        df_reference_sentences: po.DataFrame,
        embeddings_column: str = "embedding",
        model_name: str = "all-MiniLM-L6-v2",
        device: str = None,
    ):
        """
        Initialize the ResponseRater with reference sentences.

        Parameters
        ----------
        df_reference_sentences : polars.DataFrame
            DataFrame containing reference sentences and optionally pre-computed embeddings
        embeddings_column : str, optional
            Name of the column containing embeddings, by default 'embedding'.
            If this column exists, the rater operates in embedding mode.
        model_name : str, optional
            Name of the sentence-transformer model to use (text mode only), by default 'all-MiniLM-L6-v2'
        device : str, optional
            Device to run the model on ('cpu', 'cuda', etc.) (text mode only), by default None (auto-detect)
        """
        df = df_reference_sentences

        # Check if we're in embedding mode or text mode
        self.embedding_mode = embeddings_column in df.columns
        self.embeddings_column = embeddings_column if self.embedding_mode else None

        # Validate dataframe structure
        _assert_reference_sentence_dataframe_structure(df, self.embeddings_column)

        # Initialize sentence transformer model only in text mode
        self.model = None
        if not self.embedding_mode:
            self.model = SentenceTransformer(model_name, device=device)

        # Initialize storage for reference matrices and sentences
        self.reference_matrices = {}
        self.reference_sentences = {"mean": ["1", "2", "3", "4", "5"]}

        # Process each unique sentence set
        unique_sentence_set_ids = df["id"].unique().sort()
        for sentence_set in unique_sentence_set_ids:
            this_set = df.filter(po.col("id") == sentence_set).sort(by="int_response")
            sentences = this_set["sentence"].to_list()

            # Store the actual sentences for reference
            self.reference_sentences[sentence_set] = sentences

            if self.embedding_mode:
                # Use pre-computed embeddings
                embeddings = np.array(this_set[self.embeddings_column].to_list())
                M = embeddings.T  # Transpose to match expected format
            else:
                # Compute embeddings for the reference sentences
                embeddings = self.model.encode(sentences)
                M = embeddings.T  # Transpose to match expected format

            self.reference_matrices[sentence_set] = M

    def get_response_pmfs(
        self, reference_set_id, llm_responses, temperature=1.0, epsilon=0.0
    ):
        """
        Convert strings to PMFs using specified reference set.

        Parameters
        ----------
        reference_set_id : str
            ID of the reference set to use, or 'mean' to use average across all sets
        llm_responses : list of str or numpy.ndarray
            - In text mode: List of LLM response texts
            - In embedding mode: Matrix of LLM response embeddings (shape: n_responses x embedding_dim)
        temperature : float
            Get scaled pmf With temperature T:
            ``p_new[i] ~ p_old[i]^(1/T)``.
        epsilon : float, optional
            Small regularization parameter to prevent division by zero and add smoothing.
            Default is 0.0 (no regularization).

        Returns
        -------
        numpy.ndarray
            Probability mass functions for each response

        Raises
        ------
        ValueError
            If input type doesn't match the rater's mode (text vs embedding)
        """
        if self.embedding_mode:
            # Embedding mode: expect numpy array of embeddings
            if not isinstance(llm_responses, np.ndarray):
                raise ValueError(
                    "ResponseRater is in embedding mode (dataframe contains 'embedding' column). "
                    "Expected numpy array of embeddings, got: "
                    + str(type(llm_responses))
                )
            llm_response_matrix = llm_responses
        else:
            # Text mode: expect list of strings and compute embeddings
            if not isinstance(llm_responses, (list, tuple)):
                raise ValueError(
                    "ResponseRater is in text mode (no 'embedding' column in dataframe). "
                    "Expected list of text strings, got: " + str(type(llm_responses))
                )
            llm_response_matrix = self.model.encode(llm_responses)

        if isinstance(reference_set_id, str) and reference_set_id.lower() == "mean":
            # Calculate PMFs using mean over all reference sets
            llm_response_pmfs = np.array(
                [
                    compute.response_embeddings_to_pmf(llm_response_matrix, M, epsilon)
                    for M in self.reference_matrices.values()
                ]
            ).mean(axis=0)
        else:
            # Calculate PMFs using specific reference set
            M = self.reference_matrices[reference_set_id]
            llm_response_pmfs = compute.response_embeddings_to_pmf(
                llm_response_matrix, M, epsilon
            )

        if temperature != 1.0:
            llm_response_pmfs = compute.scale_pmfs(llm_response_pmfs, temperature)

        return llm_response_pmfs

    def compute_response_similarities(self, llm_responses):
        """
        Precompute per-reference-set cosine similarity statistics for responses.

        Use this together with :meth:`pmfs_from_similarities` when sweeping over
        a grid of ``(temperature, epsilon)`` values — the embedding encoding,
        normalization, and matmul run once; the inner loop becomes pure
        elementwise arithmetic on the cached row-wise reductions.

        Parameters
        ----------
        llm_responses : list of str or numpy.ndarray
            Text mode: list of strings. Embedding mode: ``(n_responses, dim)`` array.

        Returns
        -------
        dict
            Maps reference-set id (str) to a stats dict from
            :func:`compute.precompute_similarity_stats`. Keys in the dict are
            ``cos`` (``(n, 5)``), ``cos_min``, ``cos_sum`` and ``shifted_sum`` (each
            ``(n, 1)``), and ``min_indices`` (``(n,)``).
        """
        if self.embedding_mode:
            if not isinstance(llm_responses, np.ndarray):
                raise ValueError(
                    "ResponseRater is in embedding mode (dataframe contains 'embedding' column). "
                    "Expected numpy array of embeddings, got: "
                    + str(type(llm_responses))
                )
            llm_response_matrix = llm_responses
        else:
            if not isinstance(llm_responses, (list, tuple)):
                raise ValueError(
                    "ResponseRater is in text mode (no 'embedding' column in dataframe). "
                    "Expected list of text strings, got: " + str(type(llm_responses))
                )
            llm_response_matrix = self.model.encode(llm_responses)

        stats_by_ref = {}
        for ref_id, M in self.reference_matrices.items():
            cos = compute.cosine_similarity_matrix(llm_response_matrix, M)
            stats_by_ref[ref_id] = compute.precompute_similarity_stats(cos)
        return stats_by_ref

    def pmfs_from_similarities(
        self, reference_set_id, similarity_stats, temperature=1.0, epsilon=0.0
    ):
        """
        Map precomputed similarity stats to PMFs — no encoding, no matmul.

        Parameters
        ----------
        reference_set_id : str
            Reference set id, or ``'mean'`` to average PMFs across all sets.
        similarity_stats : dict
            Output of :meth:`compute_response_similarities`.
        temperature : float, default 1.0
            Temperature for ``scale_pmfs`` (applied if != 1.0).
        epsilon : float, default 0.0
            Regularization passed to ``similarities_to_pmf``.

        Returns
        -------
        numpy.ndarray, shape (n_responses, n_likert_points)
        """
        if isinstance(reference_set_id, str) and reference_set_id.lower() == "mean":
            pmfs = np.array(
                [
                    compute.similarities_to_pmf(stats, epsilon)
                    for stats in similarity_stats.values()
                ]
            ).mean(axis=0)
        else:
            pmfs = compute.similarities_to_pmf(
                similarity_stats[reference_set_id], epsilon
            )

        if temperature != 1.0:
            pmfs = compute.scale_pmfs(pmfs, temperature)
        return pmfs

    def get_anchor_kernel(self, reference_set_id, *, epsilon=0.0):
        """
        Score each reference sentence of a set as if it were a response.

        Row ``j`` is the PMF that SSR returns for a response equal to reference
        sentence ``j``. The kernel depends only on the reference sentences, their
        embeddings and ``epsilon``, never on survey responses. No temperature is
        applied, because :meth:`get_score_pmfs` scales after weighting the rows.

        Parameters
        ----------
        reference_set_id : str
            ID of the reference set.
        epsilon : float, default 0.0
            Regularization, as in :meth:`get_response_pmfs`.

        Returns
        -------
        numpy.ndarray, shape (n_likert_points, n_likert_points)

        Raises
        ------
        ValueError
            If epsilon is negative or non-finite, or the reference embeddings do
            not define a valid PMF for every sentence.
        """
        _validate_epsilon(epsilon)
        M = self.reference_matrices[reference_set_id]
        with np.errstate(divide="ignore", invalid="ignore"):
            kernel = compute.response_embeddings_to_pmf(M.T, M, epsilon)
        if not np.isfinite(kernel).all() or not np.allclose(kernel.sum(axis=1), 1.0):
            raise ValueError(
                f"Cannot compute a valid anchor kernel for set {reference_set_id!r}. "
                "Check for zero or indistinguishable reference embeddings."
            )
        return kernel

    def get_score_pmfs(
        self, reference_set_id, score_probabilities, temperature=1.0, epsilon=0.0
    ):
        """
        Convert probabilities over reference sentences into PMFs over the Likert scale.

        For one reference set, the unscaled PMF is the weighted average of
        the anchor kernel's rows.

        ``pmf = score_probabilities @ get_anchor_kernel(reference_set_id, epsilon=epsilon)``

        For a single set, putting all probability on sentence j gives the same PMF
        as scoring that sentence with :meth:`get_response_pmfs`. With ``'mean'``,
        each set uses its own sentences. The per-set PMFs are averaged before
        applying temperature scaling once, as in :meth:`get_response_pmfs`.

        Parameters
        ----------
        reference_set_id : str
            ID of the reference set, or ``'mean'`` to average over all sets.
        score_probabilities : numpy.ndarray or Mapping
            For one set: array of shape ``(n_responses, n_likert_points)`` whose
            columns are the set's sentences as levels, in ``int_response`` order,
            lowest first. The package cannot check the column order. For ``'mean'``:
            a mapping from every reference set ID to such an array, all with the
            same number of rows in the same order.
        temperature : float, default 1.0
            Temperature for ``scale_pmfs``, applied after any averaging.
        epsilon : float, default 0.0
            Regularization used for the kernel.

        Returns
        -------
        numpy.ndarray, shape (n_responses, n_likert_points)

        Raises
        ------
        ValueError
            If a probability array has the wrong shape, negative or non-finite
            values, or rows that do not sum to one, or if ``'mean'`` input does not
            cover exactly the reference sets or has arrays with different row counts.
            Also if temperature is negative or NaN. An invalid epsilon or invalid
            embeddings raise the same errors as :meth:`get_anchor_kernel`.
        """
        if isinstance(reference_set_id, str) and reference_set_id.lower() == "mean":
            if not isinstance(score_probabilities, Mapping) or set(
                score_probabilities
            ) != set(self.reference_matrices):
                raise ValueError(
                    "For 'mean', score_probabilities must map every reference set ID "
                    "to an array of score probabilities."
                )
            set_ids = self.available_reference_sets
        else:
            if isinstance(score_probabilities, Mapping):
                raise ValueError(
                    "Pass a mapping of arrays only with reference_set_id='mean'."
                )
            set_ids = [reference_set_id]
            score_probabilities = {reference_set_id: score_probabilities}

        return self._score_levels(
            set_ids, score_probabilities.__getitem__, temperature, epsilon
        )

    def _score_levels(
        self, set_ids, probabilities_for, temperature, epsilon, *, n_contexts=None
    ):
        """Score each answer before the next call can reuse its output buffer."""
        _validate_temperature(temperature)
        _validate_epsilon(epsilon)
        if not set_ids:
            raise ValueError("At least one reference set is required.")

        total = None
        for set_id in set_ids:
            kernel = self.get_anchor_kernel(set_id, epsilon=epsilon)
            probs = np.asarray(probabilities_for(set_id))
            if np.iscomplexobj(probs):
                raise ValueError(
                    f"Score probabilities for set {set_id!r} must be real."
                )
            probs = probs.astype(float, copy=False)
            if n_contexts is not None and probs.shape != (n_contexts, kernel.shape[0]):
                raise ValueError(
                    f"The model returned an array of shape {probs.shape} for set {set_id!r}. "
                    f"Expected one row per context and one column per level "
                    f"({n_contexts}, {kernel.shape[0]})."
                )
            if probs.ndim != 2 or probs.shape[1] != kernel.shape[0]:
                raise ValueError(
                    f"Expected score probabilities of shape (n_responses, {kernel.shape[0]}) "
                    f"for set {set_id!r}, got {probs.shape}."
                )
            if total is not None and probs.shape[0] != total.shape[0]:
                raise ValueError(
                    "For 'mean', every set needs the same number of rows of score probabilities."
                )
            row_sums = probs.sum(axis=1, keepdims=True)
            if (
                not np.all(np.isfinite(probs))
                or np.any(probs < 0)
                or not np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-6)
            ):
                raise ValueError(
                    f"Each row of score probabilities for set {set_id!r} must be "
                    "finite, non-negative and sum to one."
                )
            # Remove tolerated rounding error without changing the caller's array.
            pmfs = (probs / row_sums) @ kernel
            if total is None:
                total = pmfs
            else:
                total += pmfs

        total /= len(set_ids)
        if temperature != 1.0:
            total = compute.scale_pmfs(total, temperature)
        return total

    def get_decision_model_pmfs(
        self, reference_set_id, contexts, model, temperature=1.0, epsilon=0.0
    ):
        """
        Ask a decision model for probabilities over the reference sentences, then score them.

        The model is called once per reference set, with every context and a copy
        of that set's sentences in ``int_response`` order as the levels. The
        answers are validated and scored as in :meth:`get_score_pmfs`.

        Parameters
        ----------
        reference_set_id : str
            ID of the reference set, or ``'mean'`` to use and average all sets.
        contexts : iterable
            One item per respondent. Each model call receives a fresh list
            containing the same items in the same order.
        model : DecisionModel
            The decision model to use.
        temperature : float, default 1.0
            Temperature for ``scale_pmfs``, applied after any averaging.
        epsilon : float, default 0.0
            Regularization used for the kernel.

        Returns
        -------
        numpy.ndarray, shape (len(contexts), n_likert_points)

        Raises
        ------
        TypeError
            If ``model`` has no callable ``score_probabilities`` method or
            ``contexts`` is a string or bytes.
        ValueError
            If the model returns a number of rows other than ``len(contexts)``, or
            probabilities or settings that :meth:`get_score_pmfs` rejects.
        """
        if not isinstance(model, DecisionModel) or not callable(
            model.score_probabilities
        ):
            raise TypeError(
                "model must implement score_probabilities(contexts, levels)."
            )
        if isinstance(contexts, (str, bytes)):
            raise TypeError("contexts must be a sequence of contexts, not a string.")
        contexts = list(contexts)
        mean = isinstance(reference_set_id, str) and reference_set_id.lower() == "mean"
        set_ids = self.available_reference_sets if mean else [reference_set_id]

        def probabilities_for(set_id):
            return model.score_probabilities(
                contexts.copy(), self.reference_sentences[set_id].copy()
            )

        return self._score_levels(
            set_ids, probabilities_for, temperature, epsilon, n_contexts=len(contexts)
        )

    def get_survey_response_pmf(self, response_pmfs):
        """
        Calculate the overall survey response PMF by averaging individual response PMFs.

        Parameters
        ----------
        response_pmfs : numpy.ndarray
            Matrix of individual response PMFs

        Returns
        -------
        numpy.ndarray
            Average PMF representing the overall survey response
        """
        return response_pmfs.mean(axis=0)

    def get_survey_response_pmf_by_reference_set_id(
        self, reference_set_id, llm_responses, temperature=1.0, epsilon=0.0
    ):
        """
        Get the survey response PMF using a specific reference set.

        Parameters
        ----------
        reference_set_id : str
            ID of the reference set to use
        llm_responses : list of str or numpy.ndarray
            - In text mode: List of LLM response texts
            - In embedding mode: Matrix of LLM response embeddings
        temperature : float, default = 1.0
            Get scaled pmf With temperature T:
            ``p_new[i] ~ p_old[i]^(1/T)``.
        epsilon : float, optional
            Small regularization parameter to prevent division by zero and add smoothing.
            Default is 0.0 (no regularization).

        Returns
        -------
        numpy.ndarray
            Average PMF representing the overall survey response
        """
        return self.get_survey_response_pmf(
            self.get_response_pmfs(
                reference_set_id, llm_responses, temperature, epsilon
            )
        )

    def encode_texts(self, texts):
        """
        Compute embeddings for a list of texts using the loaded model.

        Note: This method is only available in text mode.

        Parameters
        ----------
        texts : list of str
            List of texts to encode

        Returns
        -------
        numpy.ndarray
            Matrix of embeddings, shape (n_texts, embedding_dim)

        Raises
        ------
        ValueError
            If called in embedding mode (no sentence transformer model loaded)
        """
        if self.embedding_mode:
            raise ValueError(
                "encode_texts() is not available in embedding mode. "
                "Embeddings should be pre-computed and provided directly."
            )
        return self.model.encode(texts)

    def get_reference_sentences(self, reference_set_id):
        """
        Get the reference sentences for a specific reference set.

        Parameters
        ----------
        reference_set_id : str
            ID of the reference set

        Returns
        -------
        list of str
            List of reference sentences
        """
        return self.reference_sentences[reference_set_id]

    @property
    def available_reference_sets(self):
        """
        Get the list of available reference set IDs.

        Returns
        -------
        list of str
            List of available reference set IDs
        """
        return list(self.reference_matrices.keys())

    @property
    def model_info(self):
        """
        Get information about the ResponseRater.

        Returns
        -------
        dict
            Dictionary containing model and mode information
        """
        info = {
            "mode": "embedding" if self.embedding_mode else "text",
            "embedding_dimension": list(self.reference_matrices.values())[0].shape[0]
            if self.reference_matrices
            else "Unknown",
        }

        if not self.embedding_mode and self.model:
            info.update(
                {
                    "model_name": str(self.model),
                    "max_seq_length": getattr(self.model, "max_seq_length", "Unknown"),
                    "device": str(self.model.device),
                }
            )

        return info
