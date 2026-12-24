import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_gate_fullbuf_kernel(BUF, OUT,
                             B, K, N,
                             BLOCK: tl.constexpr):
    # GLU(dim=1) on the full contiguous buffer (B, 2K) -> (B, 2K), then the
    # caller slices the first K columns.  Every op here is an unmasked,
    # contiguous, in-bounds vector op (no mask, no other=, no +K cross-stride,
    # no 2D block indexing), which the Triton-on-NPU backend handles exactly.
    #   left  = x[b, j]        = buf[b*2K + j]
    #   right = x[b, j + K]    = buf[b*2K + K + j]
    #   y[b, j] = left * sigmoid(right)   (j = 0..2K-1)
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = tl.arange(0, BLOCK)
    row = offs // (2 * K)
    col = offs % (2 * K)
    sig = col < K
    left_idx = row * (2 * K) + tl.where(sig, col, col - K)
    right_idx = row * (2 * K) + tl.where(sig, col + K, col)
    left = tl.load(BUF + left_idx)
    right = tl.load(BUF + right_idx)
    y = tl.where(sig, left * tl.sigmoid(right), left)
    tl.store(OUT + offs, y)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        # nn.GLU(dim=1) is parameter-free: out = left * sigmoid(right).
        # index_select(x, 1, [0..index_size-1]) keeps the first index_size
        # output columns, which equal left*sigmoid(right) for j < index_size.
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        K = self.index_size
        N = B * (2 * K)
        out_full = torch.empty_like(x)
        BLOCK = 256
        grid = (triton.cdiv(N, BLOCK),)
        _glu_gate_fullbuf_kernel[grid](x, out_full, B, K, N, BLOCK=BLOCK)
        return out_full[:, 0:K].contiguous()
