import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2x2_kernel(X, Y, N, C, H, W, Hout, Wout, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one output spatial position (h_out, w_out) for all N,C.
    # We tile over N*C with BLOCK.
    nout = Hout * Wout
    hw = pid % nout
    # We process a block of (N*C) values at this (h_out, w_out).
    h_out = hw // Wout
    w_out = hw % Wout
    base_h = h_out * 2
    base_w = w_out * 2

    # 4 input positions
    offs = tl.arange(0, BLOCK)
    nc = tl.program_id(1) * BLOCK + offs  # which (n,c) element
    nc_mask = nc < N * C

    # input layout: [N, C, H, W], contiguous
    # index for (n,c) at (h,w): ((n*C + c)*H + h)*W + w
    n = nc // C
    c = nc % C
    nchw_base = (n * C + c) * H * W

    a0 = tl.load(X + nchw_base + (base_h * W + base_w), mask=nc_mask)
    a1 = tl.load(X + nchw_base + (base_h * W + base_w + 1), mask=nc_mask)
    a2 = tl.load(X + nchw_base + ((base_h + 1) * W + base_w), mask=nc_mask)
    a3 = tl.load(X + nchw_base + ((base_h + 1) * W + base_w + 1), mask=nc_mask)

    val = tl.maximum(tl.maximum(a0, a1), tl.maximum(a2, a3))

    # output layout: [N, C, Hout, Wout]
    out_base = (n * C + c) * Hout * Wout + (h_out * Wout + w_out)
    tl.store(Y + out_base, val, mask=nc_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2
        y = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        nout = Hout * Wout
        BLOCK = 256
        n_c_blocks = triton.cdiv(N * C, BLOCK)
        grid = (nout, n_c_blocks)
        _maxpool2x2_kernel[grid](x, y, N, C, H, W, Hout, Wout, BLOCK=BLOCK)
        return y
