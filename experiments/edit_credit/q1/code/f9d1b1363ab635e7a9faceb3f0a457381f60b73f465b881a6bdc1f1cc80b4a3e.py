import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # x is a 2-D N x N tensor; out[i] = x[i, i]
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + offs * (N + 1), mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


@triton.jit
def _diag1d_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # fallback: x is 1-D N; out = x (diag of 1-D identity)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.squeeze(x)
        if x.dim() == 2 and x.shape[0] == x.shape[1]:
            n = x.shape[0]
            out = torch.empty((n,), dtype=x.dtype, device=x.device)
            BLOCK_SIZE = 32
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _diag_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
            return out
        else:
            n = x.numel()
            out = torch.empty((n,), dtype=x.dtype, device=x.device)
            BLOCK_SIZE = 32
            grid = (triton.cdiv(n, BLOCK_SIZE),)
            _diag1d_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
            return out
