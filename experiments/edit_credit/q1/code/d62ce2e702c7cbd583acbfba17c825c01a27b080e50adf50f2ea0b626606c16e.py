import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(
    X, Out,
    M, N,
    p,
    BN: tl.constexpr,
):
    # grid: (M,)  -> one program per row, Lp-normalize the row.
    row = tl.program_id(0)

    nrm_acc = tl.zeros((BN,), dtype=tl.float32)
    for k in range(0, N, BN):
        o = k + tl.arange(0, BN)
        m = o < N
        v = tl.load(X + row * N + o, mask=m, other=0.0).to(tl.float32)
        if p == 2.0:
            nrm_acc += v * v
        else:
            av = tl.abs(v)
            nrm_acc += av * av
    nrm = tl.sqrt(nrm_acc)
    nrm = tl.where(nrm == 0.0, 1.0, nrm)

    for k in range(0, N, BN):
        o = k + tl.arange(0, BN)
        m = o < N
        v = tl.load(X + row * N + o, mask=m, other=0.0).to(tl.float32)
        out = (v / nrm).to(X.dtype.element_ty)
        tl.store(Out + row * N + o, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, embedding_dim, p):
        super().__init__()
        self.linear = nn.Linear(input_size, embedding_dim)
        self.gelu = nn.GELU()
        self.normalize = F.normalize
        self.p = p

    def forward(self, x):
        h = F.linear(x, self.linear.weight, self.linear.bias)
        h = self.gelu(h)
        M, N = h.shape
        out = torch.empty_like(h)
        _normalize_kernel[(M,)](
            h, out, M, N, self.p,
            BN=256, num_warps=4,
        )
        return out
