import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Y,
                               C, W, P,
                               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C * W
    base = pid * C * W
    src = tl.where(offs < P, 0, offs - P)
    src = tl.minimum(src, W - 1)

    val = tl.load(X + base + src, mask=mask)
    tl.store(Y + base + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        N, C, W = x.shape
        P = self.padding_size
        out = torch.empty((N, C, W + 2 * P), dtype=x.dtype, device=x.device)

        # Each program handles one row of C*W elements (one (n, c) row).
        BLOCK_SIZE = triton.next_power_of_2(C * W)
        _replication_pad1d_kernel[(N,)](
            x, out, C, W, P, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
