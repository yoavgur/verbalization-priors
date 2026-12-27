"""Test how well the verbalization prior and the KL coefficient predict verbalization after RL, on unseen behaviors.

    python predict.py runs.csv

The input has one line per trained model, with columns behavior, prior, beta and rate (prior and rate in 0-1).
"""
import csv
import sys

import numpy as np


def features(prior, beta, use_prior=True, use_beta=True):
    columns = [np.ones_like(prior)]
    if use_prior:
        columns.append(prior)
    if use_beta:
        columns += [np.log10(np.where(beta > 0, beta, 1)), (beta == 0).astype(float)]
    return np.stack(columns, axis=1)


def fit(x, y, steps=100, ridge=0.02):
    """Logistic regression on rates."""
    weights = np.zeros(x.shape[1])
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ weights))
        hessian = (x * (p * (1 - p))[:, None]).T @ x + penalty + 1e-9 * np.eye(x.shape[1])
        weights += np.linalg.solve(hessian, x.T @ (y - p) - penalty @ weights)
    return weights


def auroc(scores, rates):
    """How often a CoT that verbalizes the behavior gets a higher score than one that does not. A model with rate r
    contributes r of the former and 1 - r of the latter."""
    higher = (scores[:, None] > scores[None]) + 0.5 * (scores[:, None] == scores[None])
    return rates @ higher @ (1 - rates) / (rates.sum() * (1 - rates).sum())


def held_out_scores(x, rates, behaviors):
    scores = np.zeros(len(rates))
    for behavior in set(behaviors):
        test = behaviors == behavior
        scores[test] = x[test] @ fit(x[~test], rates[~test])
    return scores


def main():
    with open(sys.argv[1]) as file:
        rows = list(csv.DictReader(file))
    behaviors = np.array([row["behavior"] for row in rows])
    prior, beta, rates = (np.array([float(row[name]) for row in rows]) for name in ("prior", "beta", "rate"))
    for name, terms in (("prior and beta", {}), ("prior", {"use_beta": False}), ("beta", {"use_prior": False})):
        print(f"{name}: AUROC {auroc(held_out_scores(features(prior, beta, **terms), rates, behaviors), rates):.2f}")


if __name__ == "__main__":
    main()
