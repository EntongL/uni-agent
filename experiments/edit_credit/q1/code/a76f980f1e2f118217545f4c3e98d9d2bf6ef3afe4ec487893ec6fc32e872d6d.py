import torch
import triton
import triton.language as tl


@triton.jit
def _sum_dim0_kernel(X, OUT, R, C, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for i in range(0, R, BLOCK_R):
        rr = i + tl.arange(0, BLOCK_R)
        mask = (rr[:, None] < R) & mask_c[None, :]
        val = tl.load(X + rr[:, None] * C + offs_c[None, :], mask=mask, other=0.0)
        acc += tl.sum(val, 0)

    optr = OUT + offs_c
    tl.store(optr, acc.to(OUT.dtype.element_ty), mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[1:], dtype=x.dtype, device=x.device)
        self._sum_dim0(x, out)
        return out

    def _sum_dim0(self, x, out):
        R, C = x.shape
        BLOCK_C = 128
        BLOCK_R = 64
        grid = (triton.cdiv(C, BLOCK_C),)
        _sum_dim0_kernel[grid](x, out, R, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
