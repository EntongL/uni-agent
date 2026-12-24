import torch
import triton
import triton.language as tl


@triton.jit
def _fused_transpose_avgpool_transpose(
    X_ptr, Out_ptr,
    B, Cin, T,
    K, S, P,
    OUT_L,
    K_P2: tl.constexpr,
    BLOCK_T: tl.constexpr,
    OUT_L_P2: tl.constexpr,
):
    """
    Fused: transpose(1,2) -> AvgPool1d(K,S,P,count_include_pad=True) -> transpose(1,2)
    Input x: (B, Cin, T), Output: (B, OUT_L, T)
    out[b, o, t] = (1/K) * sum_{k=0}^{K-1} x[b, o*S-P+k, t] (out-of-bounds contributes 0)
    """
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T

    o_offs = tl.arange(0, OUT_L_P2)
    o_valid = o_offs < OUT_L

    k_offs = tl.arange(0, K_P2)
    k_valid = k_offs < K

    # For each (o, k): source channel c = o*S - P + k
    # c shape: (OUT_L_P2, K_P2)
    c_idx = o_offs[:, None] * S - P + k_offs[None, :]  # (OUT_L_P2, K_P2)
    c_valid_2d = (c_idx >= 0) & (c_idx < Cin) & (k_valid[None, :])  # (OUT_L_P2, K_P2)

    # Load x[b, c, t] for all (o, k, t) where valid
    # We need: for each o, sum over k of x[b, o*S-P+k, t]
    # Strategy: load a 2D tile (K_P2, BLOCK_T) for each o, but o varies...
    # Better: load all needed x values as (OUT_L_P2, K_P2, BLOCK_T) - too big potentially
    # Alternative: for each k, load (OUT_L_P2, BLOCK_T) and accumulate

    acc = tl.zeros((OUT_L_P2, BLOCK_T), dtype=X_ptr.dtype.element_ty)

    for k_i in tl.range(0, K_P2):
        # For this k_i, source channel for each o: c_i = o_offs * S - P + k_i
        c_i = o_offs * S - P + k_i  # (OUT_L_P2,)
        valid_i = (c_i >= 0) & (c_i < Cin) & (k_i < K)  # (OUT_L_P2,)

        # Load x[b, c_i, t_offs]: (OUT_L_P2, BLOCK_T)
        mask_2d = valid_i[:, None] & t_mask[None, :]
        ptrs_2d = X_ptr + pid_b * (Cin * T) + c_i[:, None] * T + t_offs[None, :]
        vals_2d = tl.load(ptrs_2d, mask=mask_2d, other=0.0)
        acc += vals_2d

    acc = acc / K

    # Store out[b, o, t]
    store_mask = o_valid[:, None] & t_mask[None, :]
    out_ptrs = Out_ptr + pid_b * (OUT_L * T) + o_offs[:, None] * T + t_offs[None, :]
    tl.store(out_ptrs, acc, mask=store_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, kernel_size, stride, padding):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, Cin, T = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        OUT_L = (Cin + 2 * P - K) // S + 1

        out = torch.empty((B, OUT_L, T), dtype=x.dtype, device=x.device)

        K_P2 = triton.next_power_of_2(K)
        OUT_L_P2 = triton.next_power_of_2(OUT_L)
        BLOCK_T = 64

        grid = (B, triton.cdiv(T, BLOCK_T))
        _fused_transpose_avgpool_transpose[grid](
            x, out,
            B, Cin, T,
            K, S, P,
            OUT_L,
            K_P2=K_P2,
            BLOCK_T=BLOCK_T,
            OUT_L_P2=OUT_L_P2,
        )
        return out
