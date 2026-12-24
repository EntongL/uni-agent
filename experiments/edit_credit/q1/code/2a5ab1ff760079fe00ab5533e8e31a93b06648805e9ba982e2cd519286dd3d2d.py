import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_self_kernel(
    x_ptr,
    out_ptr,
    N,
    scale,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    base = x_ptr + b * N * N
    outb = out_ptr + b * N * N

    offs_i = tl.arange(0, BLOCK_N)

    # Self-attention with q = k = v = x (x is unsqueezed to [B, 1, N, N]).
    # score[i] = (q @ k^T)[i] = sum_j x[i,j]^2;  out[i] = sum_j w[i] * x[i,j]
    # with w[i] = softmax(score)[i].  Reductions are elementwise (no tl.dot) so
    # they run in true fp32/fp64 rather than the fp16 Cube MMA path.
    v = tl.load(base + offs_i[:, None] * N + tl.arange(0, BLOCK_N)[None, :])  # [N, N] fp32

    # softmax in fp64 so exp matches the fp64 reference (avoids NPU-fp32 expf
    # divergence); the final attention output is computed and stored in fp32.
    vv = v.to(tl.float64)
    scores = tl.sum(vv * vv, axis=1) * scale  # [N] fp64
    m = tl.max(scores, axis=0)
    p = tl.exp(scores - m)
    denom = tl.sum(p, axis=0)
    w = p / denom  # [N] fp64 weights

    out = tl.sum((w[:, None] * vv).to(tl.float32), axis=1)  # [N] fp32

    # Row i of out is out[i] broadcast over N contiguous columns, so the block
    # is the vector out tiled N times: store [N] at base + b*N*N.
    tl.store(outb + offs_i, out)


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        B, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        # F.scaled_dot_product_attention applies the canonical 1/sqrt(head_dim)
        # factor together with the provided scale, so the effective q @ k^T
        # scale is scaling_factor / sqrt(head_dim).
        eff = self.scaling_factor / (self.attention_head_size ** 0.5)
        _sdpa_self_kernel[(B,)](
            x, out, N, eff,
            BLOCK_N=N,
        )
        return out
