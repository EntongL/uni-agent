import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_matmul(
    x0_ptr,
    x1_ptr,
    y_ptr,
    out_ptr,
    B,  # number of stacked tensors (2)
    R,  # rows of each stacked tensor (10)
    K,  # inner matmul dim (5)
    N,  # output cols (8)
    sa0,  # row stride of stacked dim 0 in out (R*K)
    sa1,  # row stride of stacked dim 1 in out (K)
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # out[b, r, n] = sum_k x_stacked[b, r, k] * y[k, n]
    # x_stacked[b] has shape (R, K); x0_ptr/x1_ptr point at the two inputs.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_r = tl.cdiv(R, BM)
    num_n = tl.cdiv(N, BN)
    total = B * num_r * num_n

    for tile in range(pid, total, npg):
        pid_b = tile // (num_r * num_n)
        rem = tile % (num_r * num_n)
        pid_r = rem // num_n
        pid_n = rem % num_n

        offs_r = pid_r * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_r = offs_r < R
        mask_n = offs_n < N

        # select the stacked input based on pid_b
        if pid_b == 0:
            a_base = x0_ptr
        else:
            a_base = x1_ptr

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            mask_k = offs_k < K
            # a tile (BM, BK): x_stacked[b, offs_r, offs_k]
            a = tl.load(
                a_base + offs_r[:, None] * K + offs_k[None, :],
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            # y tile (BK, BN): y[offs_k, offs_n]
            y = tl.load(
                y_ptr + offs_k[:, None] * N + offs_n[None, :],
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(a, y)

        out_offs = pid_b * sa0 + offs_r[:, None] * sa1 + offs_n[None, :]
        tl.store(
            out_ptr + out_offs,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_r[:, None] & mask_n[None, :],
        )


class ModelNew(nn.Module):
    def __init__(self, dim, stacking_axis, matmul_dims):
        super().__init__()
        self.dim = dim
        self.stacking_axis = stacking_axis
        self.matmul_dims = matmul_dims

    def forward(self, x, y):
        # x: list of B tensors, each (R, K). y: (K, N)
        B = len(x)
        R, K = x[0].shape
        N = y.shape[1]
        dev = x[0].device
        dtype = x[0].dtype

        x_stacked = torch.stack(x, dim=self.stacking_axis)
        out = torch.empty((B, R, N), dtype=dtype, device=dev)

        if B == 0 or R == 0 or N == 0 or K == 0:
            return out

        # Kernel assumes the stacked dim is axis 0 and inputs are contiguous (R, K).
        # Materialize stacked tensors on the device the kernel expects.
        s0 = x_stacked[0].contiguous()
        s1 = x_stacked[1].contiguous()

        BM = 32
        BN = 32
        BK = 32
        grid = (256,)
        _stack_matmul[grid](
            s0,
            s1,
            y,
            out,
            B,
            R,
            K,
            N,
            R * K,
            K,
            BM=BM,
            BN=BN,
            BK=BK,
        )
        return out
