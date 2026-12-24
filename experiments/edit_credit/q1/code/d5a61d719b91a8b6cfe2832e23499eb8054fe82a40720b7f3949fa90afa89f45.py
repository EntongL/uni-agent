import torch
import triton
import triton.language as tl


@triton.jit
def _triu_avgpool2d_kernel(
    X, OUT,
    H, W, M, N,
    PH: tl.constexpr, PW: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)

    # Each program handles BLOCK_M x BLOCK_N output elements for one (b,c)
    # Output positions
    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # For adaptive avg pool with uniform pooling:
    # output(m, n) = mean of input[h, w] for h in [m*PH, (m+1)*PH), w in [n*PW, (n+1)*PW)
    # We accumulate over PH*PW terms

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    base = X + pid_bc.to(tl.int64) * (H * W)

    for dh in tl.range(0, PH):
        for dw in tl.range(0, PW):
            # For each output (m, n), the corresponding input position is:
            # h = m * PH + dh, w = n * PW + dw
            # But m and n are vectors here, so:
            h_vals = om * PH + dh  # shape (BLOCK_M,)
            w_vals = on * PW + dw  # shape (BLOCK_N,)

            # We need to load x[h_vals[i], w_vals[j]] for all i,j
            # This is a 2D gather: base + h_vals[:,None]*W + w_vals[None,:]
            # But h_vals and w_vals are not contiguous arithmetic sequences in 2D
            # Actually h_vals = om*PH + dh where om is contiguous, so h_vals is arithmetic with step PH
            # w_vals = on*PW + dw where on is contiguous, so w_vals is arithmetic with step PW

            # Load 2D tile with strides
            vals = tl.load(base + h_vals[:, None] * W + w_vals[None, :])

            # Apply triu mask: keep if w_abs >= h_abs
            # w_abs = w_vals[None, :], h_abs = h_vals[:, None]
            mask = (w_vals[None, :] >= h_vals[:, None])
            vals = tl.where(mask, vals, 0.0)

            acc += vals

    result = acc / (PH * PW)

    # Store
    out_base = OUT + pid_bc.to(tl.int64) * (M * N)
    out_ptrs = out_base + om[:, None] * N + on[None, :]
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, x):
        B, C, H, W = x.shape
        M = N = self.output_channels
        PH = H // M
        PW = W // N

        x = x.contiguous()
        out = torch.empty((B, C, M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16

        grid = (M // BLOCK_M, N // BLOCK_N, B * C)

        _triu_avgpool2d_kernel[grid](
            x, out,
            H, W, M, N,
            PH=PH, PW=PW,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        return out
