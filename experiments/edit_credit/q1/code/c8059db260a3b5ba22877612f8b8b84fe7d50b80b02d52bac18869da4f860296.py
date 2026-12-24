import torch
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_sigmoid_2d(
    X, OUT,
    B, C, H_in, W_in, H_out, W_out,
    POOL_H: tl.constexpr,
    POOL_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """2D tiled kernel: each program handles a (BLOCK_M x BLOCK_N) tile of output spatial dims for one (b,c)."""
    pid_bc = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    pid_b = pid_bc // C
    pid_c = pid_bc % C

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # oh indices
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # ow indices

    m_mask = m_offs < H_out
    n_mask = n_offs < W_out
    mask_2d = m_mask[:, None] & n_mask[None, :]

    # Input row/col bounds for each output position
    # For output row m: input rows [floor(m*H_in/H_out), ceil((m+1)*H_in/H_out))
    in_r0 = (m_offs * H_in) // H_out  # (BLOCK_M,)
    in_r1 = ((m_offs + 1) * H_in + H_out - 1) // H_out  # (BLOCK_M,)
    in_c0 = (n_offs * W_in) // W_out  # (BLOCK_N,)
    in_c1 = ((n_offs + 1) * W_in + W_out - 1) // W_out  # (BLOCK_N,)

    x_base = X + pid_bc.to(tl.int64) * (H_in * W_in)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    cnt = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)

    for dr in tl.range(0, POOL_H):
        r_idx = in_r0 + dr  # (BLOCK_M,)
        r_valid = (r_idx < in_r1) & (r_idx < H_in)  # (BLOCK_M,)
        r_bcast = r_valid[:, None]  # (BLOCK_M, 1)

        for dc in tl.range(0, POOL_W):
            c_idx = in_c0 + dc  # (BLOCK_N,)
            c_valid = (c_idx < in_c1) & (c_idx < W_in)  # (BLOCK_N,)
            c_bcast = c_valid[None, :]  # (1, BLOCK_N)

            valid = r_bcast & c_bcast & mask_2d  # (BLOCK_M, BLOCK_N)

            # Address: x_base + r_idx * W_in + c_idx
            # r_idx is (BLOCK_M,), c_idx is (BLOCK_N,)
            # Need (BLOCK_M, BLOCK_N) addressing: r_idx[:,None]*W_in + c_idx[None,:]
            offsets = x_base + r_idx.to(tl.int64)[:, None] * W_in + c_idx.to(tl.int64)[None, :]
            vals = tl.load(offsets, mask=valid, other=0.0)
            acc += vals
            cnt += tl.where(valid, 1.0, 0.0)

    # Safe divide
    cnt_safe = tl.where(cnt > 0, cnt, 1.0)
    avg = acc / cnt_safe

    # Sigmoid: 1 / (1 + exp(-x))
    sig = 1.0 / (1.0 + tl.exp(-avg))

    out_base = OUT + pid_bc.to(tl.int64) * (H_out * W_out)
    out_offsets = out_base + m_offs.to(tl.int64)[:, None] * W_out + n_offs.to(tl.int64)[None, :]
    tl.store(out_offsets, sig, mask=mask_2d)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        if isinstance(self.out_features, int):
            H_out = self.out_features
            W_out = self.out_features
        else:
            H_out, W_out = self.out_features

        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        # Max pool dimensions
        pool_h = (H_in - 1) // H_out + 1
        pool_w = (W_in - 1) // W_out + 1

        # Output tile sizes
        BLOCK_M = min(triton.next_power_of_2(H_out), 32)
        BLOCK_N = min(triton.next_power_of_2(W_out), 32)

        grid_m = triton.cdiv(H_out, BLOCK_M)
        grid_n = triton.cdiv(W_out, BLOCK_N)

        grid = (B * C, grid_m, grid_n)

        _adaptive_avgpool2d_sigmoid_2d[grid](
            x, out,
            B, C, H_in, W_in, H_out, W_out,
            POOL_H=pool_h,
            POOL_W=pool_w,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
