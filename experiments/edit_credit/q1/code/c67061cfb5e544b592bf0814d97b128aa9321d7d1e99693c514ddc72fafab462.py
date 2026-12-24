import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kern_abs_exp_f32(out_ptr, x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    r = tl.load(x_ptr + offs, mask=mask)
    r2 = r * r
    i = tl.cdiv(r2, r2)
    a = i * i
    b = i * r
    m = tl.sqrt(a + b)
    e = tl.exp(m)
    tl.store(out_ptr + offs, e, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        if n == 0:
            return torch.empty_like(x)
        out = torch.empty((n,), dtype=torch.float32, device=x.device)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _kern_abs_exp_f32[grid](out, x, n, BLOCK_SIZE=BLOCK)
        return out.view(x.shape)
