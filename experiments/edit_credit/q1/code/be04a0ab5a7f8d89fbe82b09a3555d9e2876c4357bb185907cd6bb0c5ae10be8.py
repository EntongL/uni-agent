import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sum_kernel(
    x_ptr,
    out_ptr,
    C,             # number of channels along dim=1 (64)
    P,             # number of positions (128*128)
    stride_cp,     # stride between consecutive channels (P)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * P
    row_end = tl.minimum(row_start + P, tl.num_programs(0) * P)
    for p in range(row_start, row_end):
        c_offs = tl.arange(0, BLOCK)
        mask = c_offs < C
        x = tl.load(x_ptr + c_offs * stride_cp + p, mask=mask, other=float("-inf"))
        x = x.to(tl.float32)
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        s = tl.sum(e, axis=0)
        r = s / s
        tl.store(out_ptr + p, r.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        P = H * W
        out = torch.empty((B, P), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(C)
        grid = (256,)
        _softmax_sum_kernel[grid](x, out, C, P, P, BLOCK=BLOCK, num_warps=4)
        return out.view(B, H, W)
