import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_rsqrt_kernel(x_ptr, out_ptr, n_elements, eps, clamp_min, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.maximum(x, clamp_min)
    y = tl.math.rsqrt(x + eps)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, eps, clamp_min, vector_length):
        super().__init__()
        self.eps = eps
        self.clamp_min = clamp_min
        self.vector_length = vector_length

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clamp_rsqrt_kernel[grid](
            x, out, n_elements, self.eps, self.clamp_min, BLOCK=BLOCK,
        )
        return out.view(-1, self.vector_length)
