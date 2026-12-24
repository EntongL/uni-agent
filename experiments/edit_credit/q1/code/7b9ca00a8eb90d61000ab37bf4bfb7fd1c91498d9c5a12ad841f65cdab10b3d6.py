import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_cumsum_kernel(X_ptr, OUT_ptr,
                        B, C, H, W,
                        Hc: tl.constexpr,
                        BW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    w_start = pid_w * BW
    w_offsets = w_start + tl.arange(0, BW)
    h_offsets = tl.arange(0, Hc)

    # w mask in case W is not multiple of BW
    w_mask = w_offsets < W

    # Compute product over C channels for tile (Hc, BW)
    prod_acc = tl.full((Hc, BW), 1, dtype=X_ptr.dtype.element_ty)
    for c in tl.range(0, C):
        row_ptrs = X_ptr + (pid_b * C + c) * (H * W) + h_offsets[:, None] * W + w_offsets[None, :]
        tile = tl.load(row_ptrs, mask=w_mask[None, :], other=1.0)
        prod_acc = prod_acc * tile

    # Cumulative sum along h dimension (axis 0)
    result = tl.cumsum(prod_acc, axis=0)

    # Store: out shape (B, 1, H, W), element (b, 0, h, w) at offset b*H*W + h*W + w
    out_ptrs = OUT_ptr + pid_b * H * W + h_offsets[:, None] * W + w_offsets[None, :]
    tl.store(out_ptrs, result, mask=w_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        Hc = triton.next_power_of_2(H)
        BW = 8
        num_w_blocks = triton.cdiv(W, BW)

        grid = (B, num_w_blocks)
        _prod_cumsum_kernel[grid](x, out, B, C, H, W,
                                  Hc=Hc, BW=BW)
        return out
