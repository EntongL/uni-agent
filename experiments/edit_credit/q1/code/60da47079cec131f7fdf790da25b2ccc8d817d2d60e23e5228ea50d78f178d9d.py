import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_d1_kernel(
    x_ptr,
    out_ptr,
    B,
    D1,
    D2,
    D3,
    BLOCK_D1: tl.constexpr,
):
    # Each program handles one (b, i2, i3) column along dim1.
    pid_b = tl.program_id(0)
    pid_i2 = tl.program_id(1)
    pid_i3 = tl.program_id(2)

    offs_d1 = tl.arange(0, BLOCK_D1)
    mask_d1 = offs_d1 < D1

    # mean of each column over dim2,dim3 (mean over size-1 dim1 == value)
    mean_acc = tl.zeros((BLOCK_D1,), dtype=x_ptr.dtype.element_ty)
    cnt = 0.0
    for i2 in tl.range(0, D2):
        for i3 in tl.range(0, D3):
            src = x_ptr + ((pid_b * D1 + offs_d1) * D2 + i2) * D3 + i3
            vals = tl.load(src, mask=mask_d1, other=0.0)
            mean_acc += vals
            cnt += 1.0
    mean_acc = mean_acc / cnt

    # softmax over dim1 (dim1 keptim, here D1)
    m = tl.max(mean_acc, 0)
    e = tl.exp(mean_acc - m)
    s = tl.sum(e, 0)
    res = e / s

    dst = out_ptr + ((pid_b * D1 + offs_d1) * D2 + pid_i2) * D3 + pid_i3
    tl.store(dst, res, mask=mask_d1)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, D1, D2, D3 = x.shape
        out = torch.empty_like(x)
        BLOCK_D1 = triton.next_power_of_2(max(1, D1))
        grid = (B, D2, D3)
        _mean_softmax_d1_kernel[grid](
            x, out, B, D1, D2, D3, BLOCK_D1=BLOCK_D1
        )
        return out
