import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, isin_ptr, out_ptr,
                     M, N, S,
                     BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    x = tl.load(x_ptr + pid_m * N + offs_n, mask=n_mask, other=0.0)
    x = tl.abs(x)

    found = tl.zeros([BLOCK_N], dtype=tl.int1)

    for base in range(0, S, BLOCK_S):
        offs_s = base + tl.arange(0, BLOCK_S)
        s_mask = offs_s < S
        isin = tl.load(isin_ptr + offs_s, mask=s_mask, other=0.0)
        match = (x[:, None] == isin[None, :])
        hit = tl.max(match.to(tl.int32), axis=1) > 0
        found = found | hit

    tl.store(out_ptr + pid_m * N + offs_n, found, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        M, N = x.shape[0], x.shape[1]
        S = self.isin_input.numel()

        BLOCK_N = triton.next_power_of_2(max(1, N))
        BLOCK_S = 32

        grid = (M,)
        _abs_isin_kernel[grid](x, self.isin_input, out, M, N, S,
                               BLOCK_N=BLOCK_N, BLOCK_S=BLOCK_S)
        return out
