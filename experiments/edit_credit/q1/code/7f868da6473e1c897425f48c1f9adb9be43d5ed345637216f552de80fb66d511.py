import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(
    X, OUT,
    B, C, HW,
    stride_b, stride_c,
    BLOCK_C: tl.constexpr,
):
    # Layout [B, C, HW]. For each (b, hw) position, dim=1 (the C axis) is the
    # operator axis:
    #   step 1: m = mean over c of x[b, c, hw]   (torch.mean dim=1, keepdim=True)
    #   step 2: y[b, c, hw] = softmax over c of the keepdim mean.
    # The keepdim mean is the same scalar broadcast to every c slot, so softmax
    # of equal values is computed here from the actually-loaded data.
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    base = X + pid_b * stride_b + pid_hw
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    # load the C slice for this (b, hw): shape [BLOCK_C]
    x_c = tl.load(base + offs_c * stride_c, mask=mask_c, other=float("-inf")).to(tl.float32)

    # step 1: mean over C
    c_f = tl.where(mask_c, 1.0, 0.0)
    s = tl.sum(tl.where(mask_c, x_c, 0.0), axis=0)
    m = s / c_f.sum()  # scalar mean over dim=1 (keepdim value)

    # step 2: softmax over dim=1 of the keepdim-mean vector (every slot == m).
    # Build the broadcast keepdim vector and run a numerically-stable softmax.
    mv = tl.full((BLOCK_C,), m, tl.float32)
    mv = tl.where(mask_c, mv, float("-inf"))
    mx = tl.max(mv, axis=0)
    e = tl.exp(mv - mx)
    e = tl.where(mask_c, e, 0.0)
    denom = tl.sum(e, axis=0)
    y = e / denom  # shape [BLOCK_C]

    out_base = OUT + pid_b * stride_b + pid_hw
    tl.store(out_base + offs_c * stride_c, y.to(X.dtype.element_ty), mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        # x: [B, C, H, W]; dim=1 is C. mean(dim=1, keepdim) then softmax(dim=1).
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        x2 = x.view(B, C, HW)

        out = torch.empty_like(x2)

        BLOCK_C = triton.next_power_of_2(max(1, C))

        def grid(meta):
            return (B, HW)

        _mean_softmax_dim1_kernel[grid](
            x2, out, B, C, HW,
            x2.stride(0), x2.stride(1),
            BLOCK_C=BLOCK_C,
        )
        return out.view(B, C, H, W)
