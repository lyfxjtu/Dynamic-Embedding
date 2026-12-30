"""
Calculate SAGE's embedding dimension for each snapshot from the size of the graph.

Paper: "SAGE: Scale-Aware Gradual Evolution for Continual Knowledge Graph Embedding" (KDD 2025)
  - Equation 1 (section 3.2): target number of parameters P for N training facts
  - Equation 2 (section 4.1.1): how the dimension moves towards that target

Show the dimensions of a dataset without training:
    python src/dimensions.py data/ENTITY
"""
import math
import os
import sys

# Equation 1: P = A * ln(N) + B, where P = dimension * (entities + relations).
# The paper does not print A and B: they were read from the curve drawn in its Figure 3.
A = 1789884
B = -17089007

# Confidence band of Figure 3: (N, lower P, upper P), P in millions of parameters
BAND = [
    (27900, 0.708, 1.758),
    (32000, 1.001, 1.954),
    (37000, 1.31, 2.165),
    (45000, 1.723, 2.454),
    (55000, 2.139, 2.757),
    (70000, 2.62, 3.139),
    (90000, 3.089, 3.57),
    (115000, 3.507, 4.029),
    (145000, 3.874, 4.492),
    (170000, 4.115, 4.82),
    (185900, 4.248, 5.007),
]

RATIO = 1.25  # largest growth factor for one update (section 5.1.4)
STEP = 10     # fixed increase near the target (section 5.1.4)


def _band_value(n, column):
    '''Read the lower (column 1) or upper (column 2) edge of the band at N = n.'''
    if not BAND[0][0] * 0.99 <= n <= BAND[-1][0] * 1.01:
        raise ValueError('{} training facts is outside the range of the paper\'s curve ({} to {})'.format(
            n, BAND[0][0], BAND[-1][0]))
    n = min(max(n, BAND[0][0]), BAND[-1][0])
    for left, right in zip(BAND, BAND[1:]):
        if n <= right[0]:
            ratio = (n - left[0]) / (right[0] - left[0])
            return 1e6 * (left[column] + ratio * (right[column] - left[column]))


def estimate_dimension(num_facts, num_ent, num_rel):
    '''
    Equation 1.
    :param num_facts: number of training facts seen so far
    :return: minimum, target and maximum dimension
    '''
    size = num_ent + num_rel
    low = _band_value(num_facts, 1) / size
    target = (A * math.log(num_facts) + B) / size
    high = _band_value(num_facts, 2) / size
    return low, target, high


def next_dimension(dim, low, target, high):
    '''Equation 2: dimension of the next snapshot. It never decreases.'''
    if RATIO * dim <= low:
        return RATIO * dim
    if dim <= low:
        return low
    if dim <= target:
        return target
    if dim <= high:
        return dim + STEP
    return dim


def compute_dimensions(dataset_path, snapshot_num=5):
    '''
    :param dataset_path: folder with one sub-folder per snapshot (0, 1, ...)
    :return: list with the dimension of each snapshot
    '''
    entities, relations = set(), set()
    num_facts = 0
    dims = []
    for ss_id in range(snapshot_num):
        for part in ('train', 'valid', 'test'):
            with open(os.path.join(dataset_path, str(ss_id), part + '.txt'), encoding='utf-8') as f:
                for line in f:
                    s, r, o = line.split()[:3]
                    entities.update((s, o))
                    relations.add(r)
                    if part == 'train':
                        num_facts += 1
        low, target, high = estimate_dimension(num_facts, len(entities), len(relations))
        # The paper does not say how to choose the first dimension: start at the target
        dim = next_dimension(dims[-1], low, target, high) if dims else target
        dims.append(10 * round(dim / 10))  # multiples of 10, like the default dimensions
        print('Snapshot {}: {} training facts, {} entities, {} relations | min {:.0f}, target {:.0f}, max {:.0f} -> dimension {}'.format(
            ss_id, num_facts, len(entities), len(relations), low, target, high, dims[-1]))
    return dims


if __name__ == '__main__':
    print(compute_dimensions(sys.argv[1]))
