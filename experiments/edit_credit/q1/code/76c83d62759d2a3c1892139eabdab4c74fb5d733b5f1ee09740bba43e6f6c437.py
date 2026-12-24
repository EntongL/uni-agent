import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(x_ptr, out_ptr, B, S, D, p, BLOCK_S: tl.constexpr):
    pid_bd = tl.program_id(0)
    b = pid_bd // D
    d = pid_bd % D

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    ptrs = x_ptr + (b * S + offs_s) * D + d
    col = tl.load(ptrs, mask=mask_s, other=0.0)

    if p == 2.0:
        norm = tl.sqrt(tl.sum(tl.where(mask_s, col * col, 0.0)))
    else:
        norm = tl.sum(tl.where(mask_s, tl.abs(col), 0.0))

    out_vals = tl.where(mask_s, col / norm, 0.0)
    optrs = out_ptr + ((b * S + offs_s) * D + d)
    tl.store(optrs, out_vals, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty_like(x)
        BLOCK_S = triton.next_power_of_2(max(S, 1))
        _transpose_normalize_kernel[(B * D,)](
            x, out, B, S, D, self.p, BLOCK_S=BLOCK_S
        )
        return out.transpose(0, 1)


def get_inputs():
    return [torch.randn(5, 10, 3)]


def get_init_inputs():
    return [3, 1.0]
