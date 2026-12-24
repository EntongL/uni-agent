import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_norm_kernel(x_ptr, out_ptr, norm_p, W,
                      stride_xb, stride_xh,
                      BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < W
    row_base = x_ptr + pid_b * stride_xb + pid_h * stride_xh
    vals = tl.load(row_base + offs_w, mask=mask_w, other=0.0)

    # upper triangle incl. diagonal: keep only entries where col >= row
    upper = (offs_w >= pid_h) & mask_w
    vals = tl.where(upper, vals, 0.0)
    av = tl.abs(vals)

    p = norm_p
    if p == 1.0:
        acc = tl.sum(av, 0)
    elif p == 2.0:
        acc = tl.sqrt(tl.sum(vals * vals, 0))
    elif p == float("inf"):
        acc = tl.max(av, 0)
    else:
        pp = tl.exp(tl.log(av + 1e-30) * p)
        s = tl.sum(pp, 0)
        acc = tl.exp(tl.log(s) * (1.0 / p))

    tl.store(out_ptr + pid_b * W + pid_h, acc)


class ModelNew(nn.Module):
    def __init__(self, input_dim, norm_p):
        super().__init__()
        self.input_dim = input_dim
        self.norm_p = norm_p

    def forward(self, x):
        B, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, H), device=x.device, dtype=x.dtype)
        BLOCK_W = triton.next_power_of_2(W)
        _triu_norm_kernel[(B, H)](
            x, out, self.norm_p, W,
            x.stride(0), x.stride(1),
            BLOCK_W=BLOCK_W,
        )
        return out
