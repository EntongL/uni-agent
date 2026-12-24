import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_tan_kernel(x_ptr, out_ptr,
                                  M, K, D, r,
                                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M * K * D

    out_flat = offs
    r = tl.full((), r, tl.int32)
    r = tl.where(r > 0, r, 1)
    D = tl.where(D > 0, D, 1)

    out_m = out_flat // (K * D)
    rem = out_flat % (K * D)
    out_k = rem // D
    out_d = rem % D
    in_idx = out_m * K * D + out_k * D + out_d

    xv = tl.load(x_ptr + in_idx, mask=mask)
    yv = tl.tan(xv)
    tl.store(out_ptr + out_flat, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        x0 = x.reshape(1)
        r = int(self.repeat_interleave_values)
        d = int(self.repeat_interleave_dim)
        if r <= 0:
            r = 1
        ndim = x0.dim()
        d = d % ndim
        shape = list(x0.shape)
        M = int(x0.numel()) // (shape[d] if d >= 0 else 1)
        K = shape[d] if d >= 0 else 1
        D = 1
        out_flat_len = M * K * r * D
        out = torch.empty(out_flat_len, dtype=x.dtype, device=x.device)
        if out_flat_len > 0:
            BLOCK_SIZE = 256
            grid = (triton.cdiv(out_flat_len, BLOCK_SIZE),)
            _repeat_interleave_tan_kernel[grid](x, out, M, K, D, r, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape([M] + shape[:d] + [K * r] + shape[d + 1:])


def get_inputs():
    x = torch.tensor([1, 2, 3], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [3, 0]
