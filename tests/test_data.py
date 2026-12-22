import numpy as np

from flpa.data import partition


def test_partitions_are_disjoint_and_complete():
    labels = np.repeat(np.arange(4), 10)
    for kind in ("iid", "dirichlet"):
        parts = partition(labels, 5, kind, 0.5, 4)
        flat = [i for part in parts for i in part]
        assert sorted(flat) == list(range(40))
        assert len(set(flat)) == 40

