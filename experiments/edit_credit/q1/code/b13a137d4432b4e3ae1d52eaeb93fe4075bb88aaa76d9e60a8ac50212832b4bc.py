import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(X, Mean, Out, Total, BLOCK: tl.constexpr):
    # X: (batch, flat) where flat = channels*height*width
    # out: mean over the flattened trailing dim -> (batch,)
    b = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    off = tl.arange(0, BLOCK)
    for start in range(0, Total, BLOCK):
        idx = start + off
        mask = idx < Total
        acc += tl.load(X + b * Total + idx, mask=mask, other=0.0)
    mean = tl.sum(acc) / Total
    m = tl.load(Mean)
    tl.store(Out + b, mean + m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        total = x.numel() // batch
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        _flatten_mean_kernel[(batch,)](x, self.mean, out, total, BLOCK=1024)
        return out
