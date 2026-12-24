import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(
    x_ptr, out_ptr,
    HW, C,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (b, hw) output element, i.e. one position in the
    # [B, H, W] output grid.  The reference computes
    #     x = torch.mean(x, dim=1, keepdim=True)   # [B, C, H, W] -> [B, 1, H, W]
    #     x = F.softmax(x, dim=1)                  # softmax over the size-1 dim
    # so the mean is reduced over the C (channel) axis.  After the mean the
    # remaining dim-1 has exactly one element, so softmax over it is degenerate
    # (the single entry always normalises to 1.0).  We still compute the mean
    # in Triton and form the softmax explicitly: exp(m - m) / exp(m - m) == 1.0
    # for any scalar m.
    pid = tl.program_id(0)
    b = (pid // HW).to(tl.int64)
    hw = (pid % HW).to(tl.int64)

    c = tl.arange(0, BLOCK_C).to(tl.int64)
    cmask = c < C

    # x[b, c, hw] : base = b * C * HW + hw, stride along c is HW
    base = (b * C).to(tl.int64) * HW + hw
    x = tl.load(x_ptr + base + c * HW, mask=cmask, other=0.0)

    denom = tl.sum(tl.where(cmask, 1.0, 0.0), axis=0)
    m = tl.sum(tl.where(cmask, x, 0.0), axis=0) / denom

    # softmax over a size-1 slice: exp(m - m) / exp(m - m) == 1.0 for any m
    out = tl.exp(m - m) / tl.exp(m - m)

    tl.store(out_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        HW = H * W
        out = torch.empty((batch, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(C)
        _mean_softmax_dim1_kernel[(batch * HW,)](
            x, out, HW, C, BLOCK_C=BLOCK_C,
        )
        return out
