import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(
    x_ptr,
    out_ptr,
    seq_len,          # input sequence length (even)
    out_len,          # seq_len // 2
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs = pid_c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < out_len

    # avg_pool1d over pairs (2k, 2k+1) with kernel_size=2, stride=2
    idx0 = 2 * offs
    idx1 = idx0 + 1

    base = pid_b * seq_len

    x0 = tl.load(x_ptr + base + idx0, mask=mask)
    x1 = tl.load(x_ptr + base + idx1, mask=mask)

    # mish(x) = x * tanh(softplus(x)) ; softplus(x) = log(1 + exp(x))
    sp0 = tl.log(1.0 + tl.exp(x0))
    y0 = x0 * tl.math.tanh(sp0)
    sp1 = tl.log(1.0 + tl.exp(x1))
    y1 = x1 * tl.math.tanh(sp1)

    res = (y0 + y1) * 0.5

    tl.store(out_ptr + pid_b * out_len + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, S = x.shape
        out_len = S // 2
        out = torch.empty((B, out_len), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 64
        grid = (B, triton.cdiv(out_len, BLOCK_SIZE))
        _mish_avgpool1d_kernel[grid](
            x,
            out,
            S,
            out_len,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
