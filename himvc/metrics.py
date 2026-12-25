import numpy as np
from scipy.optimize import linear_sum_assignment


def contingency(y, labels):
    _, a = np.unique(y, return_inverse=True)
    _, b = np.unique(labels, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    return table


def matched_table(table):
    size = max(table.shape)
    square = np.zeros((size, size))
    square[:table.shape[0], :table.shape[1]] = table
    rows, columns = linear_sum_assignment(-square)
    return square[:, columns[np.argsort(rows)]]


def accuracy(table):
    return np.trace(matched_table(table)) / table.sum()


def macro_f1(table):
    matched = matched_table(table)
    hits = np.diag(matched)
    denominator = matched.sum(0) + matched.sum(1)
    classes = table.shape[0]
    return np.mean(2 * hits[:classes] / np.maximum(denominator[:classes], 1))


def nmi(table):
    joint = table / table.sum()
    a, b = joint.sum(1), joint.sum(0)
    used = joint > 0
    mutual = (joint[used] * np.log(joint[used] / np.outer(a, b)[used])).sum()
    entropy = -(a * np.log(a)).sum() - (b * np.log(b)).sum()
    return 2 * mutual / entropy if entropy > 0 else 1.0


def ari(table):
    def pairs(x):
        return (x * (x - 1) / 2).sum()

    index, rows, columns = pairs(table), pairs(table.sum(1)), pairs(table.sum(0))
    n = table.sum()
    expected = rows * columns / (n * (n - 1) / 2)
    maximum = 0.5 * (rows + columns)
    return (index - expected) / (maximum - expected) if maximum != expected else 1.0


def evaluate(y, labels):
    table = contingency(np.asarray(y), np.asarray(labels))
    return {"ACC": 100 * accuracy(table), "NMI": 100 * nmi(table),
            "ARI": 100 * ari(table), "F-score": 100 * macro_f1(table)}
