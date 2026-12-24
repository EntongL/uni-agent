import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Y,
                               C, W, P,
                               BLOCK_SIZE: tl.constexpr):
    # One program per (n, c) row. X is a contiguous (N, C, W) tensor and Y a
    # contiguous (N, C, W + 2*P) tensor, so flat per-row pointer offsets are
    # valid. Scalar pointer arithmetic keeps this portable across backends.
    n = tl.program_id(0)
    c = tl.program_id(1)

    out_width = W + 2 * P
    row_in = (n * C + c) * W
    row_out = (n * C + c) * out_width

    x_ptr = X + row_in
    y_ptr = Y + row_out

    offs = tl.arange(0, BLOCK_SIZE)
    src = tl.where(offs < P, 0, offs - P)
    src = tl.minimum(src, W - 1)

    val = tl.load(x_ptr + src)
    tl.store(y_ptr + offs, val)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        N, C, W = x.shape
        P = self.padding_size

        # The input may arrive as a non-contiguous view; replicate the
        # reference which pads in contiguous row-major layout.
        x = x.contiguous()
        out = torch.empty((N, C, W + 2 * P), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(W + 2 * P)
        _replication_pad1d_kernel[(N, C)](
            x, out, C, W, P, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
