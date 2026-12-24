import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, H, W,
                        BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w_offsets = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    h_offsets = tl.arange(0, H)

    # Compute prod over channels: result shape (H, BLOCK_W)
    # Load x[pid_b, c, :, w_offsets] for each c and multiply
    # x shape: (B, C, H, W), stride: (C*H*W, H*W, W, 1)
    acc_prod = tl.full((H, BLOCK_W), 1, dtype=X_ptr.dtype.element_ty)

    for c in tl.range(0, C):
        # pointers: x[pid_b, c, h, w] for h in [0,H), w in w_offsets
        x_ptrs = X_ptr + (pid_b * C + c) * H * W + h_offsets[:, None] * W + w_offsets[None, :]
        x_tile = tl.load(x_ptrs)
        acc_prod = acc_prod * x_tile

    # cumsum over h (axis 0)
    result = tl.cumsum(acc_prod, axis=0)

    # Store to out[pid_b, 0, h, w]
    # out shape: (B, 1, H, W), so out[pid_b, 0, h, w] is at pid_b*H*W + h*W + w
    out_ptrs = OUT_ptr + pid_b * H * W + h_offsets[:, None] * W + w_offsets[None, :]
    tl.store(out_ptrs, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        BLOCK_W = min(triton.next_power_of_2(W), 32)
        num_w_blocks = triton.cdiv(W, BLOCK_W)

        grid = (B, num_w_blocks)
        _prod_cumsum_kernel[grid](x, out, B, C, H, W,
                                  BLOCK_W=BLOCK_W)
        return out
