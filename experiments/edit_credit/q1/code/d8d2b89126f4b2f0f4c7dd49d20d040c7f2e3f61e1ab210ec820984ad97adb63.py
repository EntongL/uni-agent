import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool_avgpool2d_kernel(
    X_ptr,
    Out_ptr,
    M,  # height of x
    N,  # width of x
    C,  # channels
    B,  # batch
):
    # out[b,c,oi,oj] = mean over 4 sub-windows of max(2x2 source window).
    # Source window for sub-window (a, in {0,1}x{0,1}) starts at
    #   h0 = 4*oi + 2*ah,  w0 = 4*oj + 2*aw
    # Each sub-window max is over the 2x2 block at (h0+i, w0+j), i,j in {0,1}.
    pid = tl.program_id(0)
    n_out_hw = 8 * 8  # 64
    b = pid // (C * n_out_hw)
    rem = pid % (C * n_out_hw)
    c = rem // n_out_hw
    hw = rem % n_out_hw
    oi = hw // 8
    oj = hw % 8

    base = ((b * C + c) * M + (4 * oi)) * N + (4 * oj)
    # X strides: h -> *N, w -> *1

    total = tl.zeros((), dtype=X_ptr.dtype.element_ty)
    for ah in tl.static_range(2):
        for aw in tl.static_range(2):
            h0 = 4 * oi + 2 * ah
            w0 = 4 * oj + 2 * aw
            wmax = tl.load(X_ptr + base + (2 * ah) * N + (2 * aw))
            wmax = tl.maximum(wmax, tl.load(X_ptr + base + (2 * ah) * N + (2 * aw) + 1))
            wmax = tl.maximum(wmax, tl.load(X_ptr + base + (2 * ah) * N + (2 * aw) + N))
            wmax = tl.maximum(wmax, tl.load(X_ptr + base + (2 * ah) * N + (2 * aw) + N + 1))
            total = total + wmax
    out = total / 4.0

    out_off = ((b * C + c) * 8 + oi) * 8 + oj
    tl.store(Out_ptr + out_off, out)


def _run(x):
    B, C, H, W = x.shape
    H_out = H // 4
    W_out = W // 4
    x = x.contiguous()
    out = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
    total = B * C * H_out * W_out
    _maxpool_avgpool2d_kernel[(total,)](x, out, H, W, C, B)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _run(x)
