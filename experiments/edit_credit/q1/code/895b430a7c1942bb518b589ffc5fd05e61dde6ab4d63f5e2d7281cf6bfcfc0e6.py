import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _elu_logsumexp_kernel(x_ptr, out_ptr, N, alpha, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    # elu: x if x > 0 else alpha * (exp(x) - 1)
    elu = tl.where(x > 0, x, alpha * (tl.exp(x) - 1.0))
    m = tl.max(elu, axis=0)
    # handle -inf rows safely
    m = tl.where(m == float('-inf'), 0.0, m)
    shifted = tl.exp(elu - m)
    s = tl.sum(shifted, axis=0)
    result = m + tl.log(s)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, elu_alpha):
        super().__init__()
        self.elu_alpha = elu_alpha

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _elu_logsumexp_kernel[(x.shape[0],)](
            x, out, N, self.elu_alpha, BLOCK_N=BLOCK_N
        )
        return out
