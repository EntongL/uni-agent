import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT,
                      H, W,
                      H_PER: tl.constexpr,
                      BLOCK_W: tl.constexpr):
    # grid: (cdiv(W, BLOCK_W), B * C * H)
    # each program: one (b, c, r) row, a BLOCK_W chunk of w
    # out[b, c, w] = prod_r mish(x[b, c, r, w])
    pid_w = tl.program_id(0)
    pid_bh = tl.program_id(1)

    # decompose pid_bh = ((b * C) + c) * H + r
    # C and H known: r = pid_bh % H, bc = pid_bh // H
    r = pid_bh % H
    bc = pid_bh // H

    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = offs_w < W

    # base for x[b,c,r,w] = ((bc*H) + r)*W + w
    base = (bc * H + r) * W + offs_w
    # out[b,c,w] = bc*W + w
    out_base = bc * W + offs_w

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for hh in tl.range(0, H, H_PER):
        offs_h = hh + tl.arange(0, H_PER)
        h_mask = offs_h < H
        m2 = w_mask[:, None] & h_mask[None, :]
        ptrs = base[:, None] + offs_h[None, :] * W
        x = tl.load(X + ptrs, mask=m2, other=0.0)
        sig = tl.sigmoid(x)
        m = x * sig
        acc = acc * tl.sum(m, axis=1)

    out_ptr = OUT + out_base
    tl.store(out_ptr, acc.to(out_ptr.dtype.element_ty), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, C, W), device=x.device, dtype=x.dtype)

        H_PER = min(32, H)
        BLOCK_W = min(32, W)
        grid = (triton.cdiv(W, BLOCK_W), B * C * H)
        _mish_prod_kernel[grid](x, out, H, W,
                                H_PER=H_PER, BLOCK_W=BLOCK_W)
        return out
