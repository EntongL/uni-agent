import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, B, K, H, BLOCK_K: tl.constexpr, BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    kb = tl.program_id(1)
    hb = tl.program_id(2)

    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_h = hb * BLOCK_H + tl.arange(0, BLOCK_H)

    a_ptrs = x_ptr + b * (2 * K) + offs_k[:, None] + offs_h[None, :]
    g_ptrs = x_ptr + b * (2 * K) + (offs_k[:, None] + K) + offs_h[None, :]

    a = tl.load(a_ptrs)
    g = tl.load(g_ptrs)

    o = a * tl.sigmoid(g)

    out_ptrs = out_ptr + b * K + offs_k[:, None] + offs_h[None, :]
    tl.store(out_ptrs, o)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )
        self.K = out_features

    def forward(self, x):
        x = self.glu(x)
        B, _ = x.shape
        K = self.K
        out = torch.empty((B, K), dtype=x.dtype, device=x.device)

        BLOCK_K = 32
        BLOCK_H = 16
        grid = (B, triton.cdiv(K, BLOCK_K), triton.cdiv(K, BLOCK_H))
        _glu_kernel[grid](x, out, B, K, K, BLOCK_K=BLOCK_K, BLOCK_H=BLOCK_H)
        return out
