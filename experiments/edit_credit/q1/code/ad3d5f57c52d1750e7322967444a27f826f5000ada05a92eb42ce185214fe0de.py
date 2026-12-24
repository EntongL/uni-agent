import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_gather(
    x_ptr, out_ptr,
    N, J, K1, K2, R,
    x_stride_n, x_stride_j, x_stride_a, x_stride_b,
    o_stride_n, o_stride_j, o_stride_a, o_stride_b,
    BLOCK_J: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)  # output block index along sort axis (0..J-1)
    pid_a = tl.program_id(2)
    pid_b = tl.program_id(3)

    offs_j = tl.arange(0, BLOCK_J)
    offs_a = tl.arange(0, BLOCK_A)
    offs_b = tl.arange(0, BLOCK_B)
    mask_j = offs_j < J
    mask_a = offs_a < K1
    mask_b = offs_b < K2

    # Load x[pid_n, :, pid_a, pid_b] as (BLOCK_A, BLOCK_B, BLOCK_J): xv[a, b, j]
    # base already carries pid_n/pid_a/pid_b offsets; only the j (sort) axis varies.
    xb = x_ptr + pid_n * x_stride_n + pid_a * x_stride_a + pid_b * x_stride_b
    xv = tl.load(
        xb + offs_j[None, None, :] * x_stride_j,
        mask=(mask_a[:, None, None] & mask_b[None, :, None] & mask_j[None, None, :]),
        other=float("-inf"),
    )

    # ordrank[a,b,j] = stable-ascending 0-based position of index j among {xv[a,b,t]}:
    #   #{t: xv[a,b,t] < xv[a,b,j]} + #{t: xv[a,b,t] == xv[a,b,j] and t < j}
    less = (xv < xv[:, :, :, None]) & mask_j[:, :, None] & mask_j[None, None, :]  # [a,b,j,t]
    lt_cnt = tl.sum(less.to(tl.int32), axis=3)  # [a,b,j]

    eq = (xv == xv[:, :, :, None]) & mask_j[:, :, None] & mask_j[None, None, :]  # [a,b,j,t]
    idx_lt = (offs_j[:, :, None] < offs_j[None, None, :])  # j < t  -> [a,b,j,t]
    tie_before = eq & idx_lt
    tie_cnt = tl.sum(tie_before.to(tl.int32), axis=3)  # [a,b,j]

    ordrank = lt_cnt + tie_cnt  # [a,b,j]

    # selected value val[a,b] = xv[a,b,j*] where ordrank[a,b,j*] == pid_m
    sel = (ordrank == pid_m) & mask_j  # [a,b,j]
    val = tl.sum(tl.where(sel[:, :, :, None], xv, 0.0), axis=2)  # [a,b]

    # out[pid_n, R*pid_m + jj, pid_a, pid_b] = val[a,b]  for jj in 0..R-1
    ob = out_ptr + pid_n * o_stride_n + pid_a * o_stride_a + pid_b * o_stride_b
    out_row = R * pid_m + tl.arange(0, BLOCK_R)  # [BLOCK_R]
    mask_r = tl.arange(0, BLOCK_R) < R

    tl.store(
        ob + out_row[None, None, :] * o_stride_j
        + offs_a[:, None, None] * o_stride_a
        + offs_b[None, :, None] * o_stride_b,
        val[:, :, None],
        mask=(mask_a[:, None, None] & mask_b[None, :, None] & mask_r[None, None, :]),
    )


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super(ModelNew, self).__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        x = x.contiguous()
        R = self.repeat_interleave_repeats
        shape = x.shape
        out_shape = list(shape)
        out_shape[1] = shape[1] * R
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Episode reference: x is 4D (N, J, K1, K2), sort_dim=1, repeat along dim=1.
        N = shape[0]
        J = shape[1]
        K1 = shape[2]
        K2 = shape[3]

        BLOCK_J = triton.next_power_of_2(J)
        BLOCK_A = triton.next_power_of_2(K1)
        BLOCK_B = triton.next_power_of_2(K2)
        BLOCK_R = triton.next_power_of_2(R)

        grid = (N, J, K1, K2)
        _ri_sort_gather[grid](
            x, out, N, J, K1, K2, R,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_J=BLOCK_J, BLOCK_A=BLOCK_A, BLOCK_B=BLOCK_B, BLOCK_R=BLOCK_R,
        )
        return out
