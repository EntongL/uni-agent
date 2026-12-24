import torch
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    X, OUT,
    M, N, K,          # input dims: M, N (repeated dim), K
    repeat_times,
    multiplier,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn_out = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # position in output N' = N * repeat_times
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    Np = N * repeat_times
    mask_m = rm < M
    mask_n = rn_out < Np
    mask_k = rk < K

    src_n = rn_out // repeat_times   # source index along repeated dim

    x_ptrs = X + rm[:, None, None] * (N * K) + src_n[None, :, None] * K + rk[None, None, :]
    mask = mask_m[:, None, None] & mask_n[None, :, None] & mask_k[None, None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    x = x * multiplier

    o_ptrs = OUT + rm[:, None, None] * (Np * K) + rn_out[None, :, None] * K + rk[None, None, :]
    tl.store(o_ptrs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        dim = self.input_size
        rt = self.repeat_times
        shp = list(x.shape)

        # Concrete episode: 3D input (M, N, K), repeat along dim=1.
        # Handle general 3D by permuting the repeated dim to axis 1.
        nd = x.dim()
        if nd == 3:
            M0, M1, M2 = shp
            if dim == 1:
                M, N, K = M0, M1, M2
                src_view = x
                back_perm = None
            elif dim == 0:
                pv = x.permute(1, 0, 2).contiguous()  # (M1, M0, M2)
                M, N, K = M1, M0, M2
                src_view = pv
                back_perm = (1, 0, 2)   # result (M1, M0*rt, M2) -> (M0*rt, M1, M2)
            else:  # dim == 2
                pv = x.permute(0, 2, 1).contiguous()  # (M0, M2, M1)
                M, N, K = M0, M2, M1
                src_view = pv
                back_perm = (0, 2, 1)   # result (M0, M2, M1*rt) -> (M0, M1*rt, M2)
        else:
            xf = torch.mul(x, self.multiplier)
            return torch.repeat_interleave(xf, rt, dim=dim)

        Np = N * rt
        out_flat = torch.empty((M, Np, K), device=x.device, dtype=x.dtype)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(Np, BLOCK_N), triton.cdiv(K, BLOCK_K))
        _mul_repeat_interleave_kernel[grid](
            src_view, out_flat, M, N, K, rt, self.multiplier,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        if back_perm is None:
            return out_flat
        return out_flat.permute(*back_perm).contiguous()
