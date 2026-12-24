import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_topk_fused_kernel(X, Out,
                               B, C_in, H, W,
                               SQ_DIM: tl.constexpr,
                               C_SQUEEZED: tl.constexpr,
                               K: tl.constexpr,
                               BLOCK_W: tl.constexpr):
    # Fused squeeze + topk kernel
    # X: (B, C_in, H, W) contiguous input
    # If C_SQUEEZED is True, output is (B, H, K), else (B, C_in, H, K)
    # Each program handles one output row

    pid_o = tl.program_id(0)  # flattened output row index
    pid_w_tile = tl.program_id(1)  # not used, just for grid structure

    if C_SQUEEZED:
        # Output shape: (B, H, K), input shape: (B, 1, H, W)
        # pid_o maps to (b, h)
        h_per_b = H
        b_idx = pid_o // h_per_b
        h_idx = pid_o % h_per_b
        # Input row: X[b, 0, h, :]
        x_row_start = (b_idx * 1 + 0) * H * W + h_idx * W
        # Output row: Out[b, h, :]
        o_row_start = pid_o * K
    else:
        # Output shape: (B, C_in, H, K), input shape: (B, C_in, H, W)
        # pid_o maps to (b, c, h)
        ch_per_b = C_in * H
        b_idx = pid_o // ch_per_b
        rem = pid_o % ch_per_b
        c_idx = rem // H
        h_idx = rem % H
        # Input row: X[b, c, h, :]
        x_row_start = (b_idx * C_in + c_idx) * H * W + h_idx * W
        # Output row: Out[b, c, h, :]
        o_row_start = pid_o * K

    w_offs = tl.arange(0, BLOCK_W)
    w_mask = w_offs < W

    # Load the input row
    vals = tl.load(X + x_row_start + w_offs, mask=w_mask, other=float('-inf'))

    # Top-K extraction via iterative max
    killed = tl.zeros([BLOCK_W], dtype=tl.int1)
    for ki in tl.static_range(K):
        active = tl.where(killed, float('-inf'), vals)
        cur_max = tl.max(active, axis=0)
        tl.store(Out + o_row_start + ki, cur_max)
        is_argmax = (active == cur_max) & (~killed)
        killed = killed | is_argmax


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        sq_dim = self.dim
        B, C, H, W = x.shape

        # Determine if squeeze removes dim
        c_squeezed = (sq_dim == 1) and (C == 1)

        if c_squeezed:
            out_rows = B * H
            out = torch.empty((B, H, k), dtype=x.dtype, device=x.device)
        else:
            out_rows = B * C * H
            out = torch.empty((B, C, H, k), dtype=x.dtype, device=x.device)

        x_c = x if x.is_contiguous() else x.contiguous()
        BLOCK_W = triton.next_power_of_2(W)

        _squeeze_topk_fused_kernel[(out_rows, 1)](
            x_c, out,
            B, C, H, W,
            SQ_DIM=sq_dim,
            C_SQUEEZED=c_squeezed,
            K=k,
            BLOCK_W=BLOCK_W,
        )

        return out
