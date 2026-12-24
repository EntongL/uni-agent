import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_max_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.load(y_ptr + offs, mask=mask)
    # sigmoid(y) = 1 / (1 + exp(-y)) computed via tl.exp for fp32 fidelity
    ys = 1.0 / (1.0 + tl.exp(-yv))
    res = tl.maximum(xv, ys)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        xc = x.contiguous()
        yc = y.contiguous()
        out = torch.empty_like(xc)
        N = xc.numel()
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _sigmoid_max_kernel[grid](xc, yc, out, N, BLOCK=BLOCK, num_warps=4)
        return out.reshape(orig_shape)
