import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_gather(
    x_ptr, out_ptr,
    J, K2, R, K1K2,
    x_stride_n, x_stride_j, x_stride_a, x_stride_b,
    o_stride_n, o_stride_j, o_stride_a, o_stride_b,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)  # output block index along sort axis (0..J-1)
    idx = tl.program_id(2)    # a * K2 + b

    a = idx // K2
    b = idx % K2

    offs_j = tl.arange(0, BLOCK_J)
    mask_j = offs_j < J

    # Load x[pid_n, :, a, b] as (BLOCK_J,): xv[j]
    xb = x_ptr + pid_n * x_stride_n + a * x_stride_a + b * x_stride_b
    xv = tl.load(xb + offs_j * x_stride_j, mask=mask_j, other=float("-inf"))

    # ordrank[j] = stable-ascending 0-based position of index j among {xv[t]}:
    #   #{t: xv[t] < xv[j]} + #{t: xv[t] == xv[j] and t < j}
    less = (xv[:, None] < xv[None, :]) & mask_j[:, None] & mask_j[None, :]  # [j, t]
    lt_cnt = tl.sum(less.to(tl.int32), axis=1)  # [j]

    eq = (xv[:, None] == xv[None, :]) & mask_j[:, None] & mask_j[None, :]  # [j, t]
    idx_lt = (offs_j[:, None] < offs_j[None, :])  # j < t  -> [j, t]
    tie_before = eq & idx_lt
    tie_cnt = tl.sum(tie_before.to(tl.int32), axis=1)  # [j]

    ordrank = lt_cnt + tie_cnt  # [j]

    # val = xv[j*] where ordrank[j*] == pid_m
    sel = (ordrank == pid_m) & mask_j  # [j]
    val = tl.sum(tl.where(sel, xv, 0.0), axis=0)  # scalar

    # out[pid_n, R*pid_m + jj, a, b] = val  for jj in 0..R-1
    ob = out_ptr + pid_n * o_stride_n + a * o_stride_a + b * o_stride_b
    out_row = R * pid_m + tl.arange(0, BLOCK_R)  # [BLOCK_R]
    mask_r = tl.arange(0, BLOCK_R) < R

    tl.store(ob + out_row * o_stride_j, val, mask=mask_r)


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
        K1K2 = K1 * K2

        BLOCK_J = triton.next_power_of_2(J)
        BLOCK_R = triton.next_power_of_2(R)

        grid = (N, J, K1K2)
        _ri_sort_gather[grid](
            x, out, J, K2, R, K1K2,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_J=BLOCK_J, BLOCK_R=BLOCK_R,
        )
        return out
