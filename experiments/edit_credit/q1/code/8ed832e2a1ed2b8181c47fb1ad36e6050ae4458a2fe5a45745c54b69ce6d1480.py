import torch
import triton
import triton.language as tl


@triton.jit
def _mask_transpose_kernel(
    x_ptr,          # (B, C, H, W)
    cond_ptr,       # (C,)
    out_ptr,        # (B, H, W, C)
    C, H, W,
    HW,
    CHW,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # Decompose the output linear index n (out[b,h,w,c]) into (b, h, w, c).
    rem = offs % CHW
    b = offs // CHW
    c = rem % C
    rem = rem // C
    w = rem % W
    h = rem // W

    # out index n = ((b*H + h)*W + w)*C + c  (already == offs)
    # x index = ((b*C + c)*H + h)*W + w
    x_idx = b * (C * H * W) + c * (H * W) + h * W + w

    cond = tl.load(cond_ptr + c, mask=mask, other=0.0)
    keep = cond < 0
    xv = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
    out = xv * keep

    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, condition_shape, einsum_dims):
        super().__init__()
        self.condition = torch.nn.Parameter(torch.randn(*condition_shape))
        self.einsum_dims = einsum_dims

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), dtype=x.dtype, device=x.device)

        N = B * H * W * C
        HW = H * W
        CHW = C * H * W

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mask_transpose_kernel[grid](
            x,
            self.condition,
            out,
            C, H, W,
            HW,
            CHW,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
