import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, N0, N1, N2, shift0, shift1,
                 BLOCK: tl.constexpr):
    # x shape: (N0, N1, N2), roll shifts (shift0, shift1) on dims (0, 1)
    # out[i][j][k] = x[(i - shift0) % N0][(j - shift1) % N1][k]
    pid = tl.program_id(0)
    # Each program handles a chunk of the flattened output
    # Total elements = N0 * N1 * N2
    total = N0 * N1 * N2
    # Use a 1D grid over output elements, block-sized
    offset = pid * BLOCK
    idx = offset + tl.arange(0, BLOCK)
    mask = idx < total
    # Convert linear index to (i, j, k)
    k = idx % N2
    ij = idx // N2
    j = ij % N1
    i = ij // N1
    # Source indices with roll
    src_i = (i - shift0) % N0
    src_j = (j - shift1) % N1
    src_idx = (src_i * N1 + src_j) * N2 + k
    val = tl.load(x_ptr + src_idx, mask=mask, other=0)
    tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        N0, N1, N2 = x.shape
        shift0, shift1 = self.shift
        total = N0 * N1 * N2
        BLOCK = 4096
        grid = (triton.cdiv(total, BLOCK),)
        _roll_kernel[grid](x, out, N0, N1, N2, shift0, shift1,
                           BLOCK=BLOCK)
        return out
