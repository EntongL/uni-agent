import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_col_kernel(X_ptr, OUT_ptr,
                            B, C, W,
                            H: tl.constexpr):
    # Each program handles one (b, w) column - all H elements
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w = pid_w
    b = pid_b
    h_idxs = tl.arange(0, H)

    # Load x[b, 0, h, w] as initial product accumulator
    # x[b, c, h, w] = X_ptr[b*C*H*W + c*H*W + h*W + w]
    base = b * C * H * W + w
    x_c0 = tl.load(X_ptr + base + h_idxs * W)
    prod_h = x_c0
    for c in tl.range(1, C):
        x_c = tl.load(X_ptr + base + c * H * W + h_idxs * W)
        prod_h = prod_h * x_c
    # prod_h[h] = prod_c(x[b, c, h, w])

    # Inclusive cumsum over h (1D vector of size H)
    cumsum_1d = tl.cumsum(prod_h, axis=0)

    # Store: out[b, 0, h, w] = OUT_ptr[b*H*W + h*W + w]
    out_offsets = b * H * W + h_idxs * W + w
    tl.store(OUT_ptr + out_offsets, cumsum_1d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        H_np = triton.next_power_of_2(H)
        grid = (B, W)

        _prod_cumsum_col_kernel[grid](
            x, out,
            B, C, W,
            H=H_np,
        )
        return out
