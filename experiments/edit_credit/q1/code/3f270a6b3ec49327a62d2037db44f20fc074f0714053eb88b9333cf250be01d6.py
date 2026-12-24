import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X_ptr,
    Y_ptr,
    C,          # in_channels
    L,          # sequence_length
    K,          # kernel_size
    S,          # stride
    P,          # padding
    D,          # dilation
    OUT_L,      # output sequence length
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    base = (pid_b * C + pid_c) * L

    # output positions in this tile
    offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    out_mask = offs < OUT_L

    # For each output position, scan K input positions
    m = tl.full((BLOCK_L,), float("-inf"), tl.float32)

    for k in range(K):
        in_pos = offs * S + k * D - P
        in_mask = out_mask & (in_pos >= 0) & (in_pos < L)
        vals = tl.load(X_ptr + base + in_pos, mask=in_mask, other=float("-inf"))
        vals = tl.sqrt(vals)
        m = tl.maximum(m, vals)

    tl.store(Y_ptr + (pid_b * C + pid_c) * OUT_L + offs, m, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        x = x.contiguous()
        B, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation
        out_L = (L + 2 * P - D * (K - 1) - 1) // S + 1
        y = torch.empty((B, C, out_L), device=x.device, dtype=x.dtype)

        BLOCK_L = 32
        grid = (B, C, triton.cdiv(out_L, BLOCK_L))
        _sqrt_maxpool1d_kernel[grid](
            x, y, C, L, K, S, P, D, out_L, BLOCK_L=BLOCK_L
        )
        return y
