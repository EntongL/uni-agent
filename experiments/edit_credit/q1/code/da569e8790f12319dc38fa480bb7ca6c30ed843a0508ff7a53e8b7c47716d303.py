import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           S, P, D, L, OL, C, N,
                           BK: tl.constexpr):
    # One program per output element out[b, c, j]; N = B*C*OL output elements.
    # A fixed 256-program grid loops tiles with tl.num_programs(0).
    #   out[b, c, j] = max_k sqrt(x[b, c, D*(j*S - P) + k*D])   k in [0, BK)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    for idx in range(pid, N, npg):
        j = idx % OL
        bc = idx // OL
        c = bc % C
        b = bc // C

        offs = tl.arange(0, BK)
        ix = D * (j * S - P) + offs * D
        m = (offs < BK) & (ix >= 0) & (ix < L)

        xv = tl.load(X + (b * C + c) * L + ix, mask=m, other=float('-inf'))
        xv = tl.sqrt(xv)
        out_val = tl.max(xv, 0)
        tl.store(Out + idx, out_val)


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

        N = B * C * OL
        BK = triton.next_power_of_2(self.K)
        grid = (256,)

        _sqrt_maxpool1d_kernel[grid](
            x, out,
            self.S, self.P, self.D, L, OL, C, N,
            BK,
        )
        return out
