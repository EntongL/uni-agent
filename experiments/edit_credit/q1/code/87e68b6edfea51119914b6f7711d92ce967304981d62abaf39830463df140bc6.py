import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_topk_kernel(X, Out,
                         B, C, H, W,
                         squeeze_C: tl.constexpr,
                         K: tl.constexpr,
                         W_P2: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)

    b = pid_bh // H
    h = pid_bh % H

    if squeeze_C:
        # C was 1, squeezed out. X shape is (B, 1, H, W), out shape (B, H, K)
        # X index: b * 1 * H * W + 0 * H * W + h * W + w
        x_base = X + (b * H + h) * W
        o_base = Out + (b * H + h) * K
    else:
        # X shape is (B, C, H, W), out shape (B, C, H, K)
        x_base = X + ((b * C + pid_c) * H + h) * W
        o_base = Out + ((b * C + pid_c) * H + h) * K

    offs_w = tl.arange(0, W_P2)
    mask_w = offs_w < W
    x = tl.load(x_base + offs_w, mask=mask_w, other=float('-inf'))

    for k in tl.range(0, K):
        m = tl.max(x, axis=0)
        idx = tl.argmax(x, axis=0)
        tl.store(o_base + k, m)
        x = tl.where(offs_w == idx, float('-inf'), x)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        squeeze_C = (C == 1)

        if squeeze_C:
            out_shape = (B, H, self.k)
            num_c = 1
        else:
            out_shape = (B, C, H, self.k)
            num_c = C

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        W_P2 = triton.next_power_of_2(W)
        grid = (B * H, num_c)

        _squeeze_topk_kernel[grid](
            x, out,
            B, C, H, W,
            squeeze_C=squeeze_C,
            K=self.k,
            W_P2=W_P2,
        )

        return out
