import torch
import triton
import triton.language as tl


@triton.jit
def _permute_xor_kernel(X, Out, B, C, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    if pid < B * C:
        b = pid // C
        c = pid % C
        base = (b * C + c) * H * W
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            h_prev = (h - 1) % H
            w = tl.arange(0, BLOCK_W)
            cur = tl.load(X + base + h[:, None] * W + w[None, :],
                          mask=(h[:, None] < H) & (w[None, :] < W), other=0)
            prev = tl.load(X + base + h_prev[:, None] * W + w[None, :],
                           mask=(h_prev[:, None] < H) & (w[None, :] < W), other=0)
            out = cur ^ prev
            # store into permuted layout (B, H, W, C)
            tl.store(Out + b * H * W * C + h[:, None] * W * C + w[None, :] * C + c,
                     out, mask=(h[:, None] < H) & (w[None, :] < W))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)
        grid = (B * C,)
        _permute_xor_kernel[grid](x, out, B, C, H, W, BLOCK_H=16, BLOCK_W=W)
        return out
