import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_sm_oh(X, O, nN, nK, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    idx_n = tl.arange(0, BN)
    idx_k = tl.arange(0, BK)
    mask_n = idx_n < nN
    mask_k = idx_k < nK

    xp = X + pid * nN + idx_n
    vals = tl.load(xp, mask=mask_n, other=float('-inf'))

    vm = tl.max(vals, 0)
    ev = tl.exp(vals - vm)
    sv = tl.sum(ev, 0)
    prob = ev / sv

    pm = tl.max(prob, 0)
    hit = (prob == pm) & mask_n
    sidx = tl.where(hit, idx_n, BN)
    am = tl.min(sidx, 0)

    oh_b = tl.where(idx_k == am, 1, 0).to(tl.int64)
    op = O + pid * nK + idx_k
    tl.store(op, oh_b, mask=mask_k)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super(ModelNew, self).__init__()
        self._nc = int(num_classes)
        self._dim = int(dim)

    def forward(self, x):
        x_c = x.contiguous()
        nM, nN = x_c.shape
        nK = self._nc
        BN = triton.next_power_of_2(nN)
        BK = triton.next_power_of_2(nK)
        O = torch.empty(nM, nK, device=x.device, dtype=torch.long)
        _fused_sm_oh[(nM,)](x_c, O, nN, nK, BN=BN, BK=BK)
        return O
