import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr, B, S, D, p, BLOCK_S: tl.constexpr):
    # Each program handles one (b, d) column.
    # x layout (B, S, D); out layout is the transposed (S, B, D) stored contiguously.
    # out[s, b, d] = x[s, b, d] / norm, where norm reduces over s.
    pid_bd = tl.program_id(0)
    b = pid_bd // D
    d = pid_bd % D

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    x_ptrs = x_ptr + (b * S + offs_s) * D + d
    col = tl.load(x_ptrs, mask=mask_s, other=0.0)

    if p == 2.0:
        norm = tl.sqrt(tl.sum(tl.where(mask_s, col * col, 0.0)))
    else:
        norm = tl.sum(tl.where(mask_s, tl.abs(col), 0.0))

    out_vals = tl.where(mask_s, col / norm, 0.0)
    # out index [s, b, d] in (S, B, D) contiguous -> s*(B*D) + b*D + d
    out_ptrs = out_ptr + offs_s * (B * D) + (b * D + d)
    tl.store(out_ptrs, out_vals, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), dtype=x.dtype, device=x.device)
        BLOCK_S = triton.next_power_of_2(max(S, 1))
        _transpose_normalize_kernel[(B * D,)](
            x, out, B, S, D, self.p, BLOCK_S=BLOCK_S
        )
        return out


def get_inputs():
    return [torch.randn(5, 10, 3)]


def get_init_inputs():
    return [3, 1.0]
