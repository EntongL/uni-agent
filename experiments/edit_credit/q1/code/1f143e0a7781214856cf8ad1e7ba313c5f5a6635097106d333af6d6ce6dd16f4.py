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
    base0 = o * KD - P
    # unroll over kernel taps (K is constexpr)
    m = tl.full([BLOCK_O], float("-inf"), tl.float32)
    for k in tl.static_range(K):
        idx = base0 + k * D
        valid = (idx >= 0) & (idx < S) & mask_o
        v = tl.load(X + (pid_n * C + pid_c) * S + idx, mask=valid, other=float("-inf"))
        v = tl.sqrt(v)
        m = tl.maximum(m, tl.where(valid, v, float("-inf")))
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
