import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_copy_kernel(
    x_ptr, out_ptr, N, C,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # DIAGNOSTIC: pure elementwise copy, out[i,j] = x[i,j]. No arithmetic.
    # Pass => loads/stores/dtype fine, only reduction broken. Fail => loads broken too.
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (r[:, None] < N) & (c[None, :] < C)
    v = tl.load(x_ptr + r[:, None] * C + c[None, :], mask=mask, other=0.0)
    tl.store(out_ptr + r[:, None] * C + c[None, :], v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        out = torch.empty_like(x)
        BLOCK_R = 64
        BLOCK_C = 64
        grid = (triton.cdiv(N, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _diag_copy_kernel[grid](x, out, N, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
