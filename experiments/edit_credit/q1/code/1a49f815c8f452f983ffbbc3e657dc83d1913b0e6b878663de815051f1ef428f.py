import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_maxpool1d_kernel(
    x_ptr,
    out_ptr,
    M,          # batch * channels
    L,          # input length
    L_out,      # output length = L // 2 (kernel 2, stride 2, ceil_mode False)
):
    pid = tl.program_id(0)
    m = pid // L_out
    o = pid % L_out

    base = m * L
    i0 = o * 2

    x0 = tl.load(x_ptr + base + i0)
    x1 = tl.load(x_ptr + base + i0 + 1)

    y0 = x0 * x0
    y1 = x1 * x1

    res = tl.maximum(y0, y1)
    tl.store(out_ptr + m * L_out + o, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, L = x.shape
        M = B * C
        L_out = L // 2
        out = torch.empty((B, C, L_out), dtype=x.dtype, device=x.device)

        if L_out == 0:
            return out

        x2 = x.reshape(M, L)
        out2 = out.reshape(M, L_out)

        grid = (M * L_out,)
        _square_maxpool1d_kernel[grid](x2, out2, M, L, L_out)
        return out
