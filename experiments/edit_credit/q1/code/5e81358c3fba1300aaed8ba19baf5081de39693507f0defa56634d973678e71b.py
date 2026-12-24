import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_softmax_dim1_kernel(
    X, OUT,
    C, HW,
    stride_b, stride_c,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Layout [B, C, HW]. For each (b, hw) position, dim=1 (the C axis) is the
    # operator axis:
    #   step 1: m = mean over c of x[b, c, hw]   (torch.mean dim=1, keepdim=True)
    #   step 2: y[b, c, hw] = softmax over c of the keepdim mean.
    # Each program handles a tile of BLOCK_HW consecutive hw positions for one b,
    # and the full C axis (padded to BLOCK_C).  2D tile: [BLOCK_HW, BLOCK_C].
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    offs_c = tl.arange(0, BLOCK_C)
    mask_hw = offs_hw < HW
    mask_c = offs_c < C
    mask2d = mask_hw[:, None] & mask_c[None, :]

    # ptrs[b, hw, c] = X + b*stride_b + c*stride_c + hw
    base = X + pid_b * stride_b
    ptrs = base + offs_hw[None, :] + offs_c[:, None] * stride_c
    x2 = tl.load(ptrs, mask=mask2d, other=0.0).to(tl.float32)  # [BLOCK_C, BLOCK_HW]

    # step 1: mean over C (dim=1) -> per hw
    m = tl.sum(tl.where(mask2d, x2, 0.0), axis=0) / C  # [BLOCK_HW]

    # step 2: softmax over dim=1 of keepdim-mean vector (every c slot == m_hw).
    mv = tl.broadcast_to(m[None, :], (BLOCK_C, BLOCK_HW))  # [BLOCK_C, BLOCK_HW]
    mx = tl.max(mv, axis=0)  # [BLOCK_HW]
    e = tl.exp(mv - mx[None, :])
    e = tl.where(mask2d, e, 0.0)
    denom = tl.sum(e, axis=0)  # [BLOCK_HW]
    y = e / denom[None, :]  # [BLOCK_C, BLOCK_HW]

    out_base = OUT + pid_b * stride_b
    optrs = out_base + offs_hw[None, :] + offs_c[:, None] * stride_c
    tl.store(optrs, y.to(OUT.dtype.element_ty), mask=mask2d)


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
        BLOCK_HW = 128
        num_hw_tiles = triton.cdiv(HW, BLOCK_HW)

        grid = (B, num_hw_tiles)
        _mean_softmax_dim1_kernel[grid](
            x2, out, C, HW,
            x2.stride(0), x2.stride(1),
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=BLOCK_C,
        )
        return out.view(B, C, H, W)
