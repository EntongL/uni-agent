import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    X_ptr, C_ptr,
    R, Cn,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)  # one program per output column j
    offs_c = tl.arange(0, BLOCK_C)
    base = X_ptr + pid * R * Cn

    x_col = tl.load(base + offs_c)  # [BLOCK_C]
    max_c = tl.max(x_col, axis=0)
    sum_c = tl.sum(x_col, axis=0)

    acc = tl.zeros([BLOCK_C], dtype=x_col.dtype)
    for r in range(R):
        row = tl.load(base + r * Cn + offs_c)  # [BLOCK_C]
        m_row = tl.max(row, axis=0)
        e = tl.exp(row - m_row)
        s = tl.sum(e, axis=0)
        p = e / s
        nz = (p != 0.0).to(x_col.dtype)
        acc += nz

    tl.store(C_ptr + pid, (acc + x_col - max_c - sum_c).to(tl.int32))


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R, Cn = x.shape
        out = torch.empty((Cn,), device=x.device, dtype=torch.int32)
        BLOCK_C = triton.next_power_of_2(Cn)
        _softmax_count_nonzero_kernel[(Cn,)](
            x, out, R, Cn,
            BLOCK_C=BLOCK_C,
        )
        return out
