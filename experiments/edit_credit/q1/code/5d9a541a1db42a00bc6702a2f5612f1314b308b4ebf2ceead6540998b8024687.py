import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    out_ptr,
    n_batches,
    total,
    eps,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    base = b * total
    acc = 0.0
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x * x, axis=0)
    inv = 1.0 / tl.sqrt(acc / total + eps)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * inv
        tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        n_batches = shape[0]
        total = x.numel() // n_batches
        out = torch.empty_like(x)
        BLOCK = 1024
        _rmsnorm_kernel[(n_batches,)](
            x,
            out,
            n_batches,
            total,
            self.eps,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
