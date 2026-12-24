import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, OUT, B, N, BLOCK_N: tl.constexpr):
    # X: (B, 2*N) row-major contiguous.  OUT: (B, N)
    # One program handles one full output row (all N columns).
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    a_ptrs = X + pid * (2 * N) + offs_n
    b_ptrs = X + pid * (2 * N) + N + offs_n

    a = tl.load(a_ptrs, mask=mask_n, other=0.0)
    b = tl.load(b_ptrs, mask=mask_n, other=0.0)

    out = a * tl.sigmoid(b)

    o_ptrs = OUT + pid * N + offs_n
    tl.store(o_ptrs, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        # Preserve reference attributes for parity.
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        x = x.contiguous()
        B, D = x.shape
        N = D // 2
        out = torch.empty((B, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _glu_kernel[(B,)](x, out, B, N, BLOCK_N=BLOCK_N)
        return out
