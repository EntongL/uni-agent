import torch
import triton
import triton.language as tl


@triton.jit
def _pool2x2_avg_kernel(x_ptr, out_ptr,
                        C, H, W, HOUT, WOUT,
                        BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_c = tl.program_id(2)

    h0 = pid_h * 4
    w0 = pid_w * 4

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c2 = c_off[:, None]
    w2 = tl.arange(0, BLOCK_W)[None, :]

    # 2D base [BLOCK_C, BLOCK_W]; loads keep the [BLOCK_C, BLOCK_W] shape.
    base = c2 * (H * W) + h0 * W + w0 + w2
    xptr = x_ptr + base

    # max pool 2x2 (stride 2) -> 4 local maxes, each a (BLOCK_C, BLOCK_W) tile.
    # Elementwise scalar tl.maximum (no reduce) avoids the reduce-path issues
    # in the Ascend fork.
    m00 = tl.maximum(tl.load(xptr), tl.load(xptr + W))
    m10 = tl.maximum(tl.load(xptr + 1), tl.load(xptr + 1 + W))
    m01 = tl.maximum(tl.load(xptr + W * 2), tl.load(xptr + W * 2 + W))
    m11 = tl.maximum(tl.load(xptr + 1 + W * 2), tl.load(xptr + 1 + W * 2 + W))

    # avg pool 2x2 (stride 2) -> elementwise mean of the 4 maxes (no reduce).
    avg = (m00 + m10 + m01 + m11) * 0.25

    optr = out_ptr + c2 * (HOUT * WOUT) + pid_h * WOUT + pid_w + w2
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
