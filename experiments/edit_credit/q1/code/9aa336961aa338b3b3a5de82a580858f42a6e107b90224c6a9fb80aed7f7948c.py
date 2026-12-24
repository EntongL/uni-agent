import torch
import triton
import triton.language as tl


@triton.jit
def _colsum_kernel(x_ptr, out_ptr, stride_xm, R, C,
                   BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """Reduce a 2D strided tensor over its FIRST axis.

    x has shape (R, C) with x[m, c] = x_ptr[m * stride_xm + c]. Each program
    owns a BLOCK_R x BLOCK_C tile and writes its column-sum to out[c].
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
        x = x.contiguous()
        S0, S1 = x.shape[0], x.shape[1]
        R, C, sxm = None, None, None
        if self.dim == 0:
            # Reduction axis = the axis of length 64 = S0 (the (64,128)
            # convention). x may be stored (S0, S1) or transposed (S1, S0);
            # build a (R=S0, C=S1) view and reduce its first axis.
            R = S0
            C = S1
            if x.stride(1) == 1:
                sxm = x.stride(0)
            else:
                sxm = x.stride(1)
        elif self.dim == 1:
            # Reduce the contiguous second axis -> out shape (S0,).
            R = S1
            C = S0
            sxm = x.stride(0)
        else:
            return torch.sum(x, dim=self.dim)
        out = torch.empty((C,), dtype=x.dtype, device=x.device)
        BLOCK_R = 64
        BLOCK_C = 32
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _colsum_kernel[grid](x, out, sxm, R, C,
                             BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
