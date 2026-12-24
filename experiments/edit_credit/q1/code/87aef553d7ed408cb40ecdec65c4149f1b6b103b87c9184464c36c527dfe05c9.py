import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_logsoftmax_kernel(Xp, Op,
                            NFEAT,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NFEAT
    base = Xp + row * NFEAT
    x = tl.load(base + offs, mask=mask)
    # log2
    x = tl.log2(x)
    # log_softmax along this row
    xmax = tl.max(x, 0)
    # shift for stability
    xs = x - xmax
    exps = tl.exp(xs)
    s = tl.sum(exps, 0)
    log_s = tl.log(s)
    out = xs - log_s
    op_base = Op + row * NFEAT
    tl.store(op_base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super().__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        # shape (batch, num_features), dim=1 -> reduce over features (last dim)
        NFEAT = self.num_features
        BATCH = x.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(NFEAT)
        _log2_logsoftmax_kernel[(BATCH,)](x, out, NFEAT, BLOCK_SIZE=BLOCK_SIZE)
        return out
