import torch
import triton
import triton.language as tl


@triton.jit
def _tril_isinf_kernel(X, Out, N, BLOCK: tl.constexpr):
    # X is [N, N] (single channel flattened to 2D)
    # out[i,j] = isinf(x[i,j]) if i >= j else False
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    for i in range(0, N, BLOCK):
        row = i + offs
        rowmask = row < N
        vals = tl.load(X + row * N + offs, mask=rowmask & mask, other=0)
        is_inf = (vals == float('inf')) | (vals == float('-inf'))
        result = is_inf & (row[:, None] >= offs[None, :])
        tl.store(Out + row * N + offs, result, mask=rowmask & mask)


class ModelNew(torch.nn.Module):
    def __init__(self, n_channels, window_size):
        super().__init__()
        self.window_size = window_size

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.shape[-1]
        h = x.shape[-2]
        x2d = x.reshape(-1, n)
        out2d = out.reshape(-1, n)
        BLOCK = max(16, n)
        _tril_isinf_kernel[(h,)](x2d, out2d, n, BLOCK=BLOCK)
        return out
