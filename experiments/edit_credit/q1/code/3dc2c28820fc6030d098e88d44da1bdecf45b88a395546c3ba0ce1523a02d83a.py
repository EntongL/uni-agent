import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_over_batch_kernel(tmp_ptr, out_ptr, C, W, B,
                           BB: tl.constexpr):
    # tmp: (B, C, W) - result of max over dim
    # out[c, w] = sum_b tmp[b, c, w]
    # grid: (C * W,)
    pid = tl.program_id(0)
    c = pid // W
    w = pid % W

    b_idx = tl.arange(0, BB)
    mask = b_idx < B
    # tmp[b, c, w] at offset b*C*W + c*W + w
    offsets = b_idx * C * W + c * W + w
    data = tl.load(tmp_ptr + offsets, mask=mask, other=0.0)
    res = tl.sum(data, axis=0)
    tl.store(out_ptr + c * W + w, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        # Step 1: max over dim (PyTorch for the reduction over large axis)
        tmp = torch.max(x, dim=self.dim)[0]  # (B, C, W) for dim=2
        tmp = tmp.contiguous()

        # Step 2: sum over batch using Triton kernel
        if self.dim == 2:
            out = torch.empty((C, W), device=x.device, dtype=x.dtype)
            grid = (C * W,)
        elif self.dim == 3:
            out = torch.empty((C, H), device=x.device, dtype=x.dtype)
            grid = (C * H,)
        else:
            out = torch.empty((C, H), device=x.device, dtype=x.dtype)
            grid = (C * H,)

        BB = triton.next_power_of_2(B)
        if self.dim == 2:
            _sum_over_batch_kernel[grid](tmp, out, C, W, B, BB=BB)
        else:
            # For dim=3, tmp is (B, C, H), sum over B -> (C, H)
            _sum_over_batch_kernel[grid](tmp, out, C, H, B, BB=BB)
        return out
