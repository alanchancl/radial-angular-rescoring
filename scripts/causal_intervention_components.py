"""Two separate interventions; observed targets and decoder remain directed."""
import numpy as np
import torch
from argus_local_components import LocalModel, TData


class MessageView:
    """Mirror only the already masked messages; keep reciprocal parallel messages.

    Copies attributes/weights as message context, not as reverse authentications.
    No direction parameters added; this tests shared-weight bidirectional context.
    """
    def __init__(self, data):
        self.original = data

    def __getattr__(self, key):
        return getattr(self.original, key)

    def ei_masked(self, enum, t):
        ei = self.original.ei_masked(enum, t)
        return torch.cat((ei, ei.flip(0)), dim=1)

    def ew_masked(self, enum, t):
        ew = self.original.ew_masked(enum, t)
        return None if ew is None else torch.cat((ew, ew))

    def ea_masked(self, enum, t):
        ea = self.original.ea_masked(enum, t)
        return torch.cat((ea, ea), dim=1)


class InterventionModel(LocalModel):
    def __init__(self, data, reverse=False):
        super().__init__(data, encoder='argus', temporal='gru', flows=True)
        self.reverse_messages = reverse
        self.set_data(data)

    def set_data(self, data):
        self.gcn.data = MessageView(data) if self.reverse_messages else data


def cumulative_pools(data):
    seen = np.zeros(data.num_nodes, dtype=bool)
    pools = []
    for t in range(data.T):
        seen[data.ei_masked(TData.TRAIN, t).numpy().ravel()] = True
        pools.append(np.flatnonzero(seen))
    return pools


def active_negatives(data, pools):
    """Original rejection/count/self-loop/duplicate policy, with cumulative pool.

    Validation-only edges are NOT used to construct the pool. As in baseline,
    training exclusion is TRAIN positives only; validation exclusion is separate.
    """
    result = []
    for t, pool in enumerate(pools):
        pos = data.ei_masked(TData.TRAIN, t).numpy()
        n = pos.shape[1]
        if not n:
            result.append(torch.empty((2, 0), dtype=torch.long))
            continue
        hashes = pos[0] + pos[1] * data.num_nodes
        if len(np.unique(hashes)) >= len(pool)**2:
            raise ValueError('No available negative pairs in cumulative active pool')
        pieces = []; count = 0
        while count < n:
            candidate = pool[np.random.randint(0, len(pool), (2, int(n * 1.25)))]
            keep = ~np.isin(candidate[0] + candidate[1] * data.num_nodes, hashes)
            pieces.append(candidate[:, keep]); count += int(keep.sum())
        result.append(torch.from_numpy(np.concatenate(pieces, axis=1)[:, :n]).long())
    return result
