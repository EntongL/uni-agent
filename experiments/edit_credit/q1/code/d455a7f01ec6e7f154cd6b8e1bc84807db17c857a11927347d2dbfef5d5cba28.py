import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_cosine_sqrt_kernel(
    x_ptr, out_ptr,
    N,
    lambd,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    # Hardshrink: zero out elements with |x| < lambd
    x = tl.where(tl.abs(x) > lambd, x, 0.0)
    # cosine_similarity(x, x, dim=1) = dot(x,x) / (norm(x)*norm(x)) = 1 (when nonzero)
    norm_sq = tl.sum(x * x)
    denom = tl.sqrt(norm_sq) * tl.sqrt(norm_sq)
    cos = tl.where(denom > 0, norm_sq / denom, 0.0)
    result = tl.sqrt(cos)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, shrink_lambda, input_size, output_size):
        super(ModelNew, self).__init__()
        self.shrink_lambda = shrink_lambda
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _hardshrink_cosine_sqrt_kernel[(x.shape[0],)](
            x, out, N, self.shrink_lambda, BLOCK=BLOCK,
        )
        return out
