import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    X,
    Out,
    stride_xm,
    stride_om,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    N: tl.constexpr,
    NEG_INF,
):
    row = tl.program_id(0)
    cols = tl.arange(0, N)

    # Apply the k-th diagonal upper-triangular mask: keep col >= row + K
    mask = cols >= (row + K)
    x = tl.load(X + row * stride_xm + cols, mask=mask, other=NEG_INF)

    # Repeatedly extract the largest remaining value TOPK times, writing
    # descending top values into the output row.
    for i in tl.static_range(TOPK):
        m = tl.max(x, axis=0)
        tl.store(Out + row * stride_om + i, m)
        # Remove the extracted maximum so the next iteration finds the next one.
        x = tl.where(x == m, NEG_INF, x)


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
            x.stride(0),
            out.stride(0),
            self.k,
            self.topk,
            N,
            NEG_INF,
            num_warps=4,
        )
        return out
