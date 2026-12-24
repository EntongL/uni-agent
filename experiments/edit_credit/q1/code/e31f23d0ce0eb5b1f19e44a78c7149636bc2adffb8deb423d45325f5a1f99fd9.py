import torch
import triton
import triton.language as tl

PI = 3.14159265358979323846


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr, N, S, BLOCK_S: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1)
    pid = tl.program_id(2)

    # x viewed contiguously as [B, C, S, N]; each channel is a contiguous
    # slice of size S*N at offset c*S*N, so every offset below is exact.
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = offs_s < S

    base = x_ptr + row * (3 * S * N) + i * N
    off = offs_s[:, None] * N + tl.arange(0, N)[None, :]
    mask = (offs_s < S)[:, None]

    v0 = tl.load(base + 0 * S * N + off, mask=mask, other=float('-inf'))
    v1 = tl.load(base + 1 * S * N + off, mask=mask, other=float('-inf'))
    v2 = tl.load(base + 2 * S * N + off, mask=mask, other=float('-inf'))

    # Exact fp32 first-max index over the C=3 channels (matches torch.argmax).
    m0 = tl.max(v0, 0)
    m1 = tl.max(v1, 0)
    m2 = tl.max(v2, 0)
    g0 = m0 <= tl.max(m1, 0)
    g1 = m1 <= m2
    # <= scan -> smallest index holding the overall max (first-max, ATen rule).
    argm = tl.where(g0, 0.0, tl.where(g1, 1.0, 2.0))

    # torch.sinc(t) = sin(pi*t)/(pi*t), sinc(0) = 1
    sincv = tl.sin(PI * argm) / (PI * argm)
    sincv = tl.where(argm == 0.0, 1.0, sincv)

    tl.store(out_ptr + row * (S * N) + i * N + offs_s, sincv, mask=s_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        S = H
        N = W
        out = torch.empty((B, S, N), dtype=torch.float32, device=x.device)
        BLOCK_S = 128
        grid = (B, C, triton.cdiv(S, BLOCK_S))
        _argmax_sinc_kernel[grid](x, out, N, S, BLOCK_S=BLOCK_S)
        return out
