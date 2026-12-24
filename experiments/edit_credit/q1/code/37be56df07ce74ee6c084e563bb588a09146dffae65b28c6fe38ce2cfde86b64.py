import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    X,
    Out,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    N: tl.constexpr,
    NEG_INF,
):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    cols = tl.multiple_of(cols, 8)

    # Apply the k-th diagonal upper-triangular mask: keep col >= row + K
    mask = cols >= (row + K)
    x = tl.load(X + row * N + cols, mask=mask, other=NEG_INF)

    # Sort the row descending (masked-out entries carry the sentinel).
    s = tl.sort(x, dim=0, descending=True)

    # Gather the first TOPK entries (the top-k largest values) and store them.
    k_idx = tl.arange(0, TOPK)
    k_idx = tl.multiple_of(k_idx, 8)
    vals = tl.gather(s, k_idx, dim=0)
    tl.store(Out + row * TOPK + k_idx, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super().__init__()
        self.input_size = input_size
        self.k = k
        self.topk = topk
        self.batch_size = batch_size

    def forward(self, x):
        out = torch.empty(
            (x.shape[0], self.topk), device=x.device, dtype=x.dtype
        )
        N = self.input_size
        NEG_INF = torch.finfo(x.dtype).min
        grid = (x.shape[0],)
        _triu_topk_kernel[grid](
            x,
            out,
            self.k,
            self.topk,
            N,
            NEG_INF,
            num_warps=4,
        )
        return out
