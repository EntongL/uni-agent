import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    x_ptr, out_ptr,
    C, L, Lout,
    K, S, P, D,
    BLOCK_L: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = (b * C + c) * L
    obase = (b * C + c) * Lout

    j = tl.arange(0, BLOCK_L)
    jj = (K - 1) * D

    for o0 in tl.range(0, Lout, BLOCK_OUT):
        o = o0 + tl.arange(0, BLOCK_OUT)
        p = o[:, None] * S - P + j[None, :] * jj
        mask = (p >= 0) & (p < L)
        x = tl.load(x_ptr + base + p, mask=mask, other=float("-inf"))
        x = tl.sqrt(x)
        m = tl.max(x, 1)
        tl.store(out_ptr + obase + o, m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.K = int(kernel_size)
        self.S = int(stride)
        self.P = int(padding)
        self.D = int(dilation)

    def forward(self, x):
        x = x.contiguous()
        B, C, L = x.shape
        K, S, P, D = self.K, self.S, self.P, self.D
        Lout = (L + 2 * P - D * (K - 1) - 1) // S + 1
        out = torch.empty((B, C, Lout), device=x.device, dtype=x.dtype)

        BLOCK_L = max(16, triton.next_power_of_2(K))
        BLOCK_OUT = 128
        _sqrt_maxpool1d_kernel[(B, C)](
            x, out,
            C, L, Lout,
            K, S, P, D,
            BLOCK_L=BLOCK_L,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out
