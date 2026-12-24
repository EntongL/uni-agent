import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(x_ptr, out_ptr, R, S, D, stride_r, stride_s, stride_d,
                        BLOCK_R: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    r0 = tl.program_id(0) * BLOCK_R
    d0 = tl.program_id(1) * BLOCK_D
    r = r0 + tl.arange(0, BLOCK_R)
    d = d0 + tl.arange(0, BLOCK_D)
    s = tl.arange(0, BLOCK_S)
    mask = (r[:, None, None] < R) & (d[None, :, None] < D) & (s[None, None, :] < S)
    offs = r[:, None, None] * stride_r + d[None, :, None] * stride_d + s[None, None, :] * stride_s
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cs = tl.cumsum(x, axis=2)
    y = cs * tl.sigmoid(cs)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        R, S, D = shape[0], shape[1], shape[2]
        stride_r = S * D
        stride_s = D
        stride_d = 1
        BLOCK_S = triton.next_power_of_2(S)
        BLOCK_R = 8
        BLOCK_D = 64
        grid = ((R + BLOCK_R - 1) // BLOCK_R, (D + BLOCK_D - 1) // BLOCK_D)
        _cumsum_mish_kernel[grid](
            x, out, R, S, D, stride_r, stride_s, stride_d,
            BLOCK_R=BLOCK_R, BLOCK_S=BLOCK_S, BLOCK_D=BLOCK_D,
        )
        return out
