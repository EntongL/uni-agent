import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(x_ptr, y_ptr, out_ptr,
                      M,          # x.numel()
                      block,      # d_dim * P  (P = x.stride(dim), contiguous)
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.program_id(1)          # 0 -> x, 1 -> y
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # source flat index s = offs
    A = offs // block
    out_idx = offs + (A + k) * block

    if k == 0:
        v = tl.load(x_ptr + offs, mask=mask)
    else:
        v = tl.load(y_ptr + offs, mask=mask)
    v = v * v

    tl.store(out_ptr + out_idx, v, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        dim = self.dim
        x = x.contiguous()
        y = y.contiguous()
        ndim = x.dim()
        shape = list(x.shape)
        shape.insert(dim, 2)
        out = torch.empty(shape, dtype=x.dtype, device=x.device)

        M = x.numel()
        P = x.stride(dim)                 # product of dims after `dim`
        block = x.shape[dim] * P          # d_dim * P

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(M, BLOCK_SIZE), 2)
        _stack_pow_kernel[grid](x, y, out, M, block,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
