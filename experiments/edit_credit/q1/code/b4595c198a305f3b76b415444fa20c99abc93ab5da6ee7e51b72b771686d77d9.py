import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(x_ptr, idx_ptr, out_ptr,
                        C, H, W,
                        out_h, out_w,
                        in_h, in_w,
                        F: tl.constexpr,
                        BW: tl.constexpr):
    pid_bc = tl.program_id(0)   # b * C + c
    pid_i = tl.program_id(1)    # output row i in [0, out_h)
    pid_wb = tl.program_id(2)   # output-col block in [0, in_w / BW)

    b = pid_bc // C
    c = pid_bc % C

    j = pid_wb * BW + tl.arange(0, BW)          # local output-col index j
    w2 = pid_i * in_w + j                       # global w-col index for each j
    h = tl.arange(0, F)                         # F == out_h rows

    # g[h, wt] = idx[b, c, h, w2_wt];  idx[b, c, :, w2] is (F, BW)
    base_i = idx_ptr + b * (C * F * W) + c * (F * W)
    idx = tl.load(base_i + h[:, None] * W + w2[None, :])   # (F, BW), int64

    # x[b, c, f, g[h, wt]] over f in [0, W): flat offset f*W + g[h,wt]
    base_x = x_ptr + b * (C * H * W) + c * (H * W)
    f = tl.arange(0, W)
    off = f[:, None] * W + idx[None, :, :]      # (W, F, BW)
    xg = tl.load(base_x + off)                  # (W, F, BW), all in-bounds

    # out[b, c, i, j_wt] = sum_f sum_h x[b,c,f, g[h,wt]] / (F * in_w)
    out_val = tl.sum(xg, 1)                     # (W, BW)
    out_val = tl.sum(out_val, 0)                # (BW,)
    out_val = out_val / (F * in_w)

    tl.store(out_ptr + b * (C * out_h * out_w) + c * (out_h * out_w)
             + pid_i * out_w + j, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        out_h, out_w = self.pool_output_size
        in_w = W // out_w

        # gather indices are consumed as raw integer pointers; normalise to int64.
        idx = indices.to(torch.int64)

        out = torch.empty((B, C, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_W = 8
        while BLOCK_W > 1 and in_w % BLOCK_W != 0:
            BLOCK_W //= 2

        grid = (B * C, out_h, in_w // BLOCK_W)
        _gather_pool_kernel[grid](
            x, idx, out,
            C, H, W,
            out_h, out_w,
            in_h := H // out_h, in_w,
            F=F,
            BLOCK_W=BLOCK_W,
        )
        return out
