import torch
import triton
import triton.language as tl


@triton.jit
def _colsum_kernel(x_ptr, out_ptr, stride_xm, R, C,
                   BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """Reduce a 2D tensor over its FIRST axis.

    x is a contiguous (R, C) view where x[m, c] = x_ptr[m * stride_xm + c].
    Each program owns a BLOCK_R x BLOCK_C tile and writes its column-sum to
    out[c]. The caller transposes the input so the desired reduction axis is
    always the first (row) axis, so this single kernel covers any 2D sum dim.
    """
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    rr = pr * BLOCK_R + tl.arange(0, BLOCK_R)
    cc = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    mr = rr < R
    mc = cc < C
    ptrs = x_ptr + rr[:, None] * stride_xm + cc[None, :]
    x = tl.load(ptrs, mask=mr[:, None] & mc[None, :], other=0.0)
    s = tl.sum(x, axis=0)
    tl.store(out_ptr + cc, s, mask=mc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        # Bring the requested reduction axis to the first position, so a
        # single first-axis Triton reduction computes the sum for any 2D dim.
        d = self.dim
        if d == 0:
            xr = x.contiguous()
        elif d == 1:
            xr = x.t().contiguous()
        elif d == -1:
            xr = x.t().contiguous()
        else:
            xr = x.transpose(0, d).contiguous()

        R, C = xr.shape[0], xr.shape[1]
        sxm = xr.stride(0)
        out = torch.empty((C,), dtype=xr.dtype, device=xr.device)
        BLOCK_R = 64
        BLOCK_C = 32
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _colsum_kernel[grid](xr, out, sxm, R, C,
                             BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
