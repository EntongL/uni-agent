import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, OUT,
                B, N,
                BLOCK_B: tl.constexpr, BLOCK_N: tl.constexpr):
    # X: (B, 2*N) row-major contiguous.  OUT: (B, N)
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    mask_b = offs_b < B
    mask_n = offs_n < N
    mask2d = mask_b[:, None] & mask_n[None, :]

    a_ptrs = X + offs_b[:, None] * (2 * N) + offs_n[None, :]
    b_ptrs = X + offs_b[:, None] * (2 * N) + (N + offs_n)[None, :]

    a = tl.load(a_ptrs, mask=mask2d, other=0.0)
    b = tl.load(b_ptrs, mask=mask2d, other=0.0)

    sig_b = tl.sigmoid(b)
    out = a * sig_b

    o_ptrs = OUT + offs_b[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, out, mask=mask2d)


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
        BLOCK_N = max(16, triton.next_power_of_2(N))
        BLOCK_B = 1
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(N, BLOCK_N))
        _glu_kernel[grid](x, out, B, N, BLOCK_B=BLOCK_B, BLOCK_N=BLOCK_N)
        return out
