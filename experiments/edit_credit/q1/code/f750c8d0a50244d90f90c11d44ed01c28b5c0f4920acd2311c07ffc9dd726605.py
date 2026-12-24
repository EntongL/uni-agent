import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_partial(x_ptr, ssq_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    s = tl.sum(x * x, axis=0)
    tl.atomic_add(ssq_ptr + row, s)


@triton.jit
def _rmsnorm_apply(x_ptr, ssq_ptr, out_ptr, eps, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    ssq = tl.load(ssq_ptr + row)
    rstd = tl.rsqrt(ssq / N + eps)
    tl.store(out_ptr + row * N + cols, (x * rstd).to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = self.normalized_shape[-1]
        x = x.contiguous()
        total_rows = x.numel() // N
        BLOCK = triton.next_power_of_2(N)
        ssq = torch.zeros(total_rows, dtype=torch.float32, device=x.device)
        out = torch.empty_like(x)
        _rmsnorm_partial[(total_rows,)](
            x, ssq, N, BLOCK=BLOCK, num_warps=4
        )
        _rmsnorm_apply[(total_rows,)](
            x, ssq, out, self.eps, N, BLOCK=BLOCK, num_warps=4
        )
        return out
