import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    X_ptr, C_ptr,
    R, Cn,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK_R)
    offs_c = tl.arange(0, BLOCK_C)
    base = X_ptr + pid * R * Cn
    mask_c = offs_c < Cn
    mask_r = offs_r < R
    mask = mask_r[:, None] & mask_c[None, :]

    # Load the full column [R, C] for this output element.
    x = tl.load(base + offs_r[:, None] * Cn + offs_c[None, :], mask=mask, other=float("-inf"))

    # softmax over rows (dim 0)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m[None, :])
    s = tl.sum(e, axis=0)
    p = e / s

    # count_nonzero over rows (dim 0)
    nz = tl.sum((p != 0.0).to(tl.int32), axis=0)
    nz_scalar = tl.sum(tl.where(mask_c, nz, 0))
    tl.store(C_ptr + pid, nz_scalar)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R, Cn = x.shape
        out = torch.empty((Cn,), device=x.device, dtype=torch.int32)
        BLOCK_R = triton.next_power_of_2(R)
        BLOCK_C = triton.next_power_of_2(Cn)
        _softmax_count_nonzero_kernel[(Cn,)](
            x, out, R, Cn,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return out
