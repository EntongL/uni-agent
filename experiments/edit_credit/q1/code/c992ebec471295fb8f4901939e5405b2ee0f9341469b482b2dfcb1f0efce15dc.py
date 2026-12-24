import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr,
                               B, dim1, dim2,
                               BLOCK_B: tl.constexpr, BLOCK_D: tl.constexpr):
    pid_b = tl.program_id(0)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    bmask = offs_b < B

    acc = tl.zeros((BLOCK_B, BLOCK_D), dtype=tl.int1)
    for start in tl.range(0, dim1, BLOCK_D):
        offs_d = start + tl.arange(0, BLOCK_D)
        dmask = (offs_d < dim1) & (offs_d < dim2)
        # left operand: x[b, d]
        lm = bmask[:, None] & dmask[None, :]
        a = tl.load(x_ptr + offs_b[:, None] * dim2 + offs_d[None, :], mask=lm, other=0.0)
        # right operand: x[b, d + dim1]
        rm = bmask[:, None] & (offs_d < (dim2 - dim1))[None, :]
        b = tl.load(x_ptr + offs_b[:, None] * dim2 + (offs_d + dim1)[None, :], mask=rm, other=0.0)
        acc = acc | (a != 0.0) | (b != 0.0)

    ooffs = offs_b[:, None] * dim1 + tl.arange(0, BLOCK_D)[None, :]
    tl.store(out_ptr + ooffs, acc, mask=bmask[:, None] & (tl.arange(0, BLOCK_D)[None, :] < dim1))


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        dim1 = self.input_dim1
        dim2 = self.input_dim2
        out = torch.empty((B, dim1), dtype=torch.bool, device=x.device)
        BLOCK_B = 16
        BLOCK_D = max(16, triton.next_power_of_2(dim1))
        _flatten_logical_or_kernel[(B // BLOCK_B + 1,)](
            x, out, B, dim1, dim2,
            BLOCK_B=BLOCK_B, BLOCK_D=BLOCK_D,
        )
        return out
