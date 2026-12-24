import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(
    x_ptr,
    out_ptr,
    N, C, W,
    P,          # padding on each side (left/right equal)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * (W + 2 * P)
    mask = offs < total
    idx = tl.where(mask, offs, 0)

    j = idx % (W + 2 * P)
    tmp = idx // (W + 2 * P)
    c = tmp % C
    n = tmp // C

    src = j - P
    src = tl.maximum(tl.minimum(src, W - 1), 0)

    src_off = (n * C + c) * W + src
    x_val = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    tl.store(out_ptr + idx, x_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        if isinstance(padding_size, (tuple, list)):
            self.p = int(padding_size[0])
        else:
            self.p = int(padding_size)

    def forward(self, x):
        N, C, W = x.shape
        P = self.p
        Wout = W + 2 * P
        out = torch.empty((N, C, Wout), device=x.device, dtype=x.dtype)
        total = N * C * Wout
        BLOCK = 128
        grid = (triton.cdiv(total, BLOCK),)
        _replication_pad1d_kernel[grid](
            x, out, N, C, W, P, BLOCK=BLOCK
        )
        return out
