import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool_kernel(x_ptr, out_ptr,
                         B, S,
                         BLOCK_OUT: tl.constexpr):
    # Each program handles BLOCK_OUT output columns for one row.
    # out[j] = (mish(x[2j]) + mish(x[2j+1])) * 0.5
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_j = pid_c * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mask_j = offs_j < (S // 2)

    idx0 = 2 * offs_j
    idx1 = 2 * offs_j + 1

    base = x_ptr + pid_b * S
    x0 = tl.load(base + idx0, mask=mask_j)
    x1 = tl.load(base + idx1, mask=mask_j)

    # mish(x) = x * tanh(log(1 + exp(x)))
    soft0 = tl.log(1.0 + tl.exp(x0))
    soft1 = tl.log(1.0 + tl.exp(x1))
    m0 = x0 * tl.math.tanh(soft0)
    m1 = x1 * tl.math.tanh(soft1)

    out = (m0 + m1) * 0.5

    out_base = out_ptr + pid_b * (S // 2)
    tl.store(out_base + offs_j, out, mask=mask_j)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        out = torch.empty((B, S // 2), device=x.device, dtype=x.dtype)

        BLOCK_OUT = 256
        grid = (B, triton.cdiv(S // 2, BLOCK_OUT))
        _mish_avgpool_kernel[grid](x, out, B, S, BLOCK_OUT=BLOCK_OUT)
        return out
