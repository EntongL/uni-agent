import torch
import triton
import triton.language as tl


@triton.jit
def _pool2x2_avg_kernel(x_ptr, out_ptr,
                        C, H, W, HOUT, WOUT,
                        BLOCK_C, BLOCK_W):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_c = tl.program_id(2)

    h0 = pid_h * 4
    w0 = pid_w * 4

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    w_off = tl.arange(0, BLOCK_W)

    base = c_off[:, None] * (H * W) + h0 * W + w0

    xptr = x_ptr + base

    neg_inf = tl.cast(float("-inf"), x_ptr.dtype.element_ty)

    # max pool 2x2 (stride 2) -> 4 local maxes, each a (BLOCK_C, BLOCK_W) tile
    m00 = tl.max(tl.max(tl.load(xptr), tl.load(xptr + W), 1), 0)
    m10 = tl.max(tl.max(tl.load(xptr + 1), tl.load(xptr + 1 + W), 1), 0)
    m01 = tl.max(tl.max(tl.load(xptr + W * 2), tl.load(xptr + W * 2 + W), 1), 0)
    m11 = tl.max(tl.max(tl.load(xptr + 1 + W * 2), tl.load(xptr + 1 + W * 2 + W), 1), 0)

    # avg pool 2x2 (stride 2) -> mean of the 4 maxes
    avg = (m00 + m10 + m01 + m11) / 4.0

    optr = out_ptr + c_off * (HOUT * WOUT) + pid_h * WOUT + pid_w
    tl.store(optr, avg.to(optr.dtype.element_ty))


def _run(x):
    B, C, H, W = x.shape
    HOUT = H // 4
    WOUT = W // 4

    out = torch.empty((B, C, HOUT, WOUT), device=x.device, dtype=x.dtype)

    BLOCK_C = max(1, triton.next_power_of_2(C))
    BLOCK_W = max(1, triton.next_power_of_2(WOUT))

    grid = (HOUT, WOUT, B)
    _pool2x2_avg_kernel[grid](x, out, C, H, W, HOUT, WOUT,
                              BLOCK_C, BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run(x)
