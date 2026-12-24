import torch
import triton
import triton.language as tl


@triton.jit
def _maximum_isinf_kernel(X, S, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    s = tl.load(S)
    m = tl.maximum(x, s)
    pos_inf = tl.full((), float("inf"), dtype=x.dtype)
    neg_inf = tl.full((), float("-inf"), dtype=x.dtype)
    isinf = (m == pos_inf) | (m == neg_inf)
    tl.store(OUT + offs, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, initial_tensor):
        super().__init__()
        self.initial_tensor = torch.nn.Parameter(initial_tensor)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _maximum_isinf_kernel[grid](x, self.initial_tensor, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
