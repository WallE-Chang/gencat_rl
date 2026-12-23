"""Between-item PCM with a correlated Gaussian prior and joint score recovery."""

from itertools import combinations
from statistics import NormalDist

import numpy as np

from .irt import probabilities


def fit_correlated_prior(observed, item_dimensions, model):
    """Fit latent correlations by pairwise marginal likelihood of visible answers.

    The item intercepts and N(0,1) marginal scales come from the aligned PCM.
    Each pair uses respondents with at least one visible answer in both dimensions.
    """
    theta = model["theta"]
    log_prob = np.log(probabilities(theta, model["intercepts"]))
    n_dimensions = len(np.unique(item_dimensions))
    dimension_likelihoods = []
    for dimension in range(n_dimensions):
        items = np.flatnonzero(item_dimensions == dimension)
        log_likelihood = np.zeros((len(observed), len(theta)))
        for item in items:
            values = observed[:, item]
            seen = values >= 0
            log_likelihood[seen] += log_prob[item].T[values[seen]]
        log_likelihood -= log_likelihood.max(axis=1, keepdims=True)
        dimension_likelihoods.append(np.exp(log_likelihood))

    x, y = theta[:, None], theta[None, :]
    squared_sum = x**2 + y**2
    cross_product = x*y
    pairwise = np.eye(n_dimensions)
    diagnostics = []
    for first, second in combinations(range(n_dimensions), 2):
        matched = ((observed[:, item_dimensions == first] >= 0).any(axis=1)
                   & (observed[:, item_dimensions == second] >= 0).any(axis=1))
        if not matched.any():
            raise ValueError(f"No joint observations for dimensions {first}, {second}")
        first_likelihood = dimension_likelihoods[first][matched]
        second_likelihood = dimension_likelihoods[second][matched].T.copy()

        def mean_log_likelihood(rho):
            weights = np.exp(-(squared_sum - 2*rho*cross_product)/(2*(1-rho**2)))
            weights /= weights.sum()
            mass = np.einsum("ij,ji->i", first_likelihood @ weights, second_likelihood)
            return np.log(mass).mean()

        lo, hi = -0.98, 0.98
        fraction = (np.sqrt(5)-1)/2
        left, right = hi-fraction*(hi-lo), lo+fraction*(hi-lo)
        left_ll, right_ll = mean_log_likelihood(left), mean_log_likelihood(right)
        for _ in range(25):
            if left_ll < right_ll:
                lo, left, left_ll = left, right, right_ll
                right = lo+fraction*(hi-lo)
                right_ll = mean_log_likelihood(right)
            else:
                hi, right, right_ll = right, left, left_ll
                left = hi-fraction*(hi-lo)
                left_ll = mean_log_likelihood(left)
        rho = float((lo+hi)/2)
        pairwise[first, second] = pairwise[second, first] = rho
        diagnostics.append(dict(dimensions=[first, second], n=int(matched.sum()), rho=rho,
                                gain_over_independent=float(mean_log_likelihood(rho)
                                                            - mean_log_likelihood(0))))

    # Pairwise fitting can yield a matrix outside the positive-definite cone.
    eigen_min = np.linalg.eigvalsh(pairwise).min()
    shrinkage = max(0., (0.001-eigen_min)/(1-eigen_min)) if eigen_min < 0.001 else 0.
    correlation = (1-shrinkage)*pairwise + shrinkage*np.eye(n_dimensions)
    return correlation, diagnostics, float(shrinkage)


def normal_points(count, dimensions, seed):
    """Shifted Halton points mapped to independent standard normal variates."""
    bases = (2, 3, 5, 7, 11)
    if not 1 <= dimensions <= len(bases):
        raise ValueError("Halton integration supports one to five dimensions")
    shifts = np.random.default_rng(seed).random(dimensions)
    points = np.empty((count, dimensions))
    normal = NormalDist()
    for dimension, base in enumerate(bases[:dimensions]):
        index = np.arange(1, count+1)
        radical_inverse = np.zeros(count)
        place = 1/base
        while index.any():
            index, digit = np.divmod(index, base)
            radical_inverse += place*digit
            place /= base
        uniform = np.clip((radical_inverse+shifts[dimension]) % 1, 1e-12, 1-1e-12)
        points[:, dimension] = [normal.inv_cdf(u) for u in uniform]
    return points


class CorrelatedPCM:
    """Joint Bayesian scoring and one-step selection for the observed sum scores."""

    def __init__(self, intercepts, item_dimensions, correlation, count, seed):
        self.dimensions = np.asarray(item_dimensions)
        self.n_items, self.n_categories = intercepts.shape
        self.categories = np.arange(self.n_categories)
        n_dimensions = len(correlation)
        self.membership = np.eye(n_dimensions)[self.dimensions]
        theta = normal_points(count, n_dimensions, seed) @ np.linalg.cholesky(correlation).T
        item_probabilities = np.empty((count, self.n_items, self.n_categories))
        for dimension in range(n_dimensions):
            mask = self.dimensions == dimension
            item_probabilities[:, mask] = probabilities(theta[:, dimension], intercepts[mask]).transpose(1, 0, 2)
        self.mean = item_probabilities @ self.categories
        self.log_likelihood = np.ascontiguousarray(np.log(item_probabilities).transpose(1, 2, 0))
        self.flat_probabilities = item_probabilities.reshape(count, -1)
        self.flat_item_moments = (item_probabilities*self.mean[..., None]).reshape(count, -1)
        self.dimension_item_means = [
            np.ascontiguousarray(self.mean[:, self.dimensions == dimension].T)
            for dimension in range(n_dimensions)
        ]

    @staticmethod
    def normalize(log_weights):
        weights = np.exp(log_weights-log_weights.max(axis=1, keepdims=True))
        return weights/weights.sum(axis=1, keepdims=True)

    def score(self, observed, weights):
        expected = weights @ self.mean
        return np.where(observed >= 0, observed, expected) @ self.membership

    def selection_gains(self, observed, weights):
        """Expected reduction in summed posterior variances over full raw scores."""
        shape = (len(observed), self.n_items, self.n_categories)
        unseen = observed < 0
        mass = (weights @ self.flat_probabilities).reshape(shape)
        item_moments = (weights @ self.flat_item_moments).reshape(shape)
        gain = np.zeros(observed.shape)
        for dimension, means in enumerate(self.dimension_item_means):
            mask = self.dimensions == dimension
            remaining_sum = unseen[:, mask] @ means
            posterior_mean = np.einsum("ij,ij->i", weights, remaining_sum)
            centered = weights*(remaining_sum-posterior_mean[:, None])
            numerator = (centered @ self.flat_probabilities).reshape(shape)
            # Replace the candidate's conditional item mean by its actual category.
            numerator[:, mask] += mass[:, mask]*self.categories - item_moments[:, mask]
            gain += (numerator**2/mass).sum(axis=-1)
        gain[~unseen] = -np.inf
        return gain
