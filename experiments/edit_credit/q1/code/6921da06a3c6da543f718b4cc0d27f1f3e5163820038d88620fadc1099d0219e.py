import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(x_ptr, y_ptr, out_ptr, dim, N, BLOCK: tl.constexpr):
    # x, y are 2D [64, 128]. out is [64, 2, 128] if dim=0 else [64, 128, 2]
    # We process element-wise over the flattened output.
    # Total elements in output = 64 * 128 * 2 = 16384
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N
    mask = offs < total
    if dim == 0:
        # out shape [2, 64, 128], out[i, r, c] = (x[r,c] if i==0 else y[r,c])^2
        i = offs // (64 * 128)
        rem = offs % (64 * 128)
        r = rem // 128
        c = rem % 128
        src_idx = r * 128 + c
        x_val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        y_val = tl.load(y_ptr + src_idx, mask=mask, other=0.0)
        val = tl.where(i == 0, x_val, y_val)
        tl.store(out_ptr + offs, val * val, mask=mask)
    else:
        # out shape [64, 128, 2], out[r, c, i] = (x[r,c] if i==0 else y[r,c])^2
        rem = offs // 2
        i = offs % 2
        r = rem // 128
        c = rem % 128
        src_idx = r * 128 + c
        x_val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
        y_val = tl.load(y_ptr + src_idx, mask=mask, other=0.0)
        val = tl.where(i == 0, x_val, y_val)
        tl.store(out_ptr + offs, val * val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        out = torch.empty((2, x.shape[0], x.shape[1]) if self.dim == 0 else (x.shape[0], x.shape[1], 2), device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _stack_pow_kernel[grid](x, y, out, self.dim, total, BLOCK=BLOCK)
        return out
