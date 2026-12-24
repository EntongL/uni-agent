import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Y,
                           S, out_len, KD, P, C,
                           K: tl.constexpr, D: tl.constexpr,
                           BLOCK_O: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    o = tl.arange(0, BLOCK_O)
    mask_o = o < out_len
    base = o * KD - P + tl.arange(0, K)[:, None] * D
    sel = (base >= 0) & (base < S) & mask_o[None, :]
    gather = tl.load(X + (pid_n * C + pid_c) * S + base + o[None, :],
                     mask=sel, other=float("-inf"))
    g = tl.sqrt(gather)
    m = tl.max(tl.where(sel, g, float("-inf")), axis=0)
    tl.store(Y + (pid_n * C + pid_c) * out_len + o, m, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C, S = x.shape
        K = self.kernel_size
        KD = self.stride
        P = self.padding
        D = self.dilation
        out_len = (S + 2 * P - D * (K - 1) - 1) // KD + 1
        out = torch.empty((N, C, out_len), device=x.device, dtype=x.dtype)

        BLOCK_O = 256
        while BLOCK_O < out_len:
            BLOCK_O *= 2

        _sqrt_maxpool1d_kernel[(N, C)](
            x, out, S, out_len, KD, P, C, K=K, D=D, BLOCK_O=BLOCK_O
        )
        return out
