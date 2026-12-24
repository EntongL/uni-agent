import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X_ptr, OUT_ptr,
                        N, C, M,
                        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)

    n = pid // (M // BLOCK_M)
    m_block = pid % (M // BLOCK_M)

    m_start = m_block * BLOCK_M
    m_offs = m_start + tl.arange(0, BLOCK_M)
    n_offs = tl.arange(0, BLOCK_N)
    c_offs = tl.arange(0, BLOCK_C)

    # (BLOCK_C, BLOCK_N, BLOCK_M) view over the channels reduction dim
    x_ptr = (X_ptr + (n * C + c_offs[:, None, None]) * M
             + n_offs[None, :, None] * M + m_offs[None, None, :])
    mask = (c_offs < C)[:, None, None] & (n_offs < N)[None, :, None] & (m_offs < M)[None, None, :]
    x = tl.load(x_ptr, mask=mask, other=float('-inf'))

    # silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
    sx = x / (1.0 + tl.exp(-x))

    # argmax over channels (dim 0). Masked channels -> -inf so they never win.
    sx = tl.where(mask, sx, float('-inf'))
    idx = tl.argmax(sx, 0)

    out_ptr = OUT_ptr + n * M + n_offs[:, None] * M + m_offs[None, :]
    out_mask = (n_offs < N)[:, None] & (m_offs < M)[None, :]
    tl.store(out_ptr, idx.to(out_ptr.dtype.element_ty), mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        N, C, H, W = x.shape
        M = H * W
        out = torch.empty((N, H, W), device=x.device, dtype=torch.int64)

        BLOCK_N = 1
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_M = 32

        grid = (N * (M // BLOCK_M),)
        _silu_argmax_kernel[grid](x, out, N, C, M,
                                  BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, BLOCK_M=BLOCK_M)
        return out
