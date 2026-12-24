import torch
import triton
import triton.language as tl


@triton.jit
def _triu_adaptive_avg_pool2d_kernel(
    X, Out,
    H, W, out_H, out_W,
    HW,  # H * W
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Grid: (out_H, out_W, B*C)
    # Each program computes one output scalar Out[bc, pi, pj]
    pi = tl.program_id(0)
    pj = tl.program_id(1)
    bc = tl.program_id(2)

    # Adaptive avg pool region boundaries (floor/ceil semantics)
    row_start = (pi * H) // out_H
    row_end = ((pi + 1) * H + out_H - 1) // out_H
    col_start = (pj * W) // out_W
    col_end = ((pj + 1) * W + out_W - 1) // out_W

    nR = row_end - row_start
    nC = col_end - col_start

    total = tl.zeros((BLOCK_R, BLOCK_C), dtype=X.dtype.element_ty)

    r_base = tl.arange(0, BLOCK_R)
    c_base = tl.arange(0, BLOCK_C)

    for r_off in tl.range(0, nR, BLOCK_R):
        r_idx = row_start + r_off + r_base
        r_valid = (r_off + r_base) < nR
        for c_off in tl.range(0, nC, BLOCK_C):
            c_idx = col_start + c_off + c_base
            c_valid = (c_off + c_base) < nC

            mask_2d = r_valid[:, None] & c_valid[None, :]
            # triu: keep element if col >= row (upper triangle including diagonal)
            triu_mask = (c_idx[None, :] >= r_idx[:, None])

            ptr = X + bc * HW + r_idx[:, None] * W + c_idx[None, :]
            x_val = tl.load(ptr, mask=mask_2d, other=0.0)
            x_val = tl.where(triu_mask & mask_2d, x_val, 0.0)
            total += x_val

    avg = tl.sum(total) / (nR * nC)

    out_ptr = Out + bc * (out_H * out_W) + pi * out_W + pj
    tl.store(out_ptr, avg)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, x):
        B, C, H, W = x.shape
        out_H = self.output_channels
        out_W = self.output_channels

        x_contig = x.contiguous()
        out_flat = torch.empty((B * C, out_H, out_W), device=x.device, dtype=x.dtype)

        HW = H * W
        # Max pool region size
        max_pool_h = (H + out_H - 1) // out_H
        max_pool_w = (W + out_W - 1) // out_W

        BLOCK_R = max(triton.next_power_of_2(max_pool_h), 2)
        BLOCK_C = max(triton.next_power_of_2(max_pool_w), 2)

        grid = (out_H, out_W, B * C)
        _triu_adaptive_avg_pool2d_kernel[grid](
            x_contig, out_flat,
            H, W, out_H, out_W,
            HW,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )

        return out_flat.view(B, C, out_H, out_W)
