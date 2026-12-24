import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           K, S, P, D, L, OL, C,
                           BK: tl.constexpr):
    # Each program computes ONE output element out[b, c, j].
    #   out[b, c, j] = max_k sqrt(x[b, c, D*(j*S - P) + k*D])   k in [0, K)
    bc = tl.program_id(0)
    j = tl.program_id(1)
    b = bc // C
    c = bc - b * C

    offs = tl.arange(0, BK)
    idx = D * (j * S - P) + offs * D
    mask = (offs < K) & (idx >= 0) & (idx < L)

    ptr = X + (b * C + c) * L + idx
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    x = tl.sqrt(x)

    out_val = tl.max(x, 0)
    tl.store(Out + (b * C + c) * OL + j, out_val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.K = kernel_size
        self.S = stride
        self.P = padding
        self.D = dilation

    def forward(self, x):
        B, C, L = x.shape
        x = x.contiguous()
        OL = (L + 2 * self.P - self.D * (self.K - 1) - 1) // self.S + 1
        out = torch.empty((B, C, OL), dtype=x.dtype, device=x.device)

        BK = triton.next_power_of_2(self.K)
        grid = (B * C, OL)

        _sqrt_maxpool1d_kernel[grid](
            x, out,
            self.K, self.S, self.P, self.D, L, OL, C,
            BK,
        )
        return out
