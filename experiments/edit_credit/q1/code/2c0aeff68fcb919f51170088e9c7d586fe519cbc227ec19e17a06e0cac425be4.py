import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, W,
                        H: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    h_all = tl.arange(0, H)

    # Load all channels for all h, for this w block
    # X shape: (B, C, H, W)
    # For each c, load (H, BLOCK_W)
    prod_acc = tl.zeros((H, BLOCK_W), dtype=X_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        x_tile = tl.load(X_ptr + (pid_b * C + c) * H * W + h_all[:, None] * W + w_offsets[None, :])
        if c == 0:
            prod_acc = x_tile
        else:
            prod_acc = prod_acc * x_tile
    # prod_acc[h, w] = prod_c x[b, c, h, w]

    # Cumsum over h (axis 0)
    cumsum_result = tl.cumsum(prod_acc, axis=0)

    # Store to OUT: shape (B, 1, H, W)
    out_ptrs = OUT_ptr + pid_b * H * W + h_all[:, None] * W + w_offsets[None, :]
    tl.store(out_ptrs, cumsum_result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        H_cp = triton.next_power_of_2(H)
        BLOCK_W = min(triton.next_power_of_2(W), 32)
        grid = (B, triton.cdiv(W, BLOCK_W))

        _prod_cumsum_kernel[grid](
            x, out,
            B, C, W,
            H=H_cp,
            BLOCK_W=BLOCK_W,
        )
        return out
