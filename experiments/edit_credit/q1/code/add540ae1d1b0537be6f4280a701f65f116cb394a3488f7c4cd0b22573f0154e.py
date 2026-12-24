import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    A_ptr, B_ptr, Bias_ptr, C_ptr, Out_ptr,
    Bsz, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = tl.program_id(1)

    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    A_base = A_ptr + batch * M * K
    B_base = B_ptr + batch * K * N

    A_ptrs = A_base + rm[:, None] * K + rk[None, :]
    B_ptrs = B_base + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(A_ptrs)
        b = tl.load(B_ptrs)
        a2d = tl.reshape(a, (BM, BK, 1))
        b2d = tl.reshape(b, (1, BK, BN))
        acc += tl.sum(a2d * b2d, axis=1)
        A_ptrs += BK
        B_ptrs += BK * N

    bias_ptrs = Bias_ptr + batch * M * N + rm[:, None] * N + rn[None, :]
    bias = tl.load(bias_ptrs)
    c_ptrs = C_ptr + batch * M * N + rm[:, None] * N + rn[None, :]
    c = tl.load(c_ptrs)

    x = acc + bias.to(tl.float32)
    ne = (x != c.to(tl.float32))
    out = tl.where(ne, 1.0, 0.0).to(Out_ptr.dtype.element_ty)

    out_ptrs = Out_ptr + batch * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, out)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        Bsz, M, K = A.shape
        _, K2, N = B.shape
        out = torch.empty((Bsz, M, N), dtype=torch.int8, device=A.device)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), Bsz)
        _baddbmm_ne_kernel[grid](
            A, B, self.bias, C, out,
            Bsz, M, N, K,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
        )
        return out


if __name__ == "__main__":
    Bsz = 128
    M, N, K = 32, 64, 16
    ref = Model(Bsz, M, N, K)
    cand = ModelNew(Bsz, M, N, K)
    A = torch.randn(Bsz, M, K)
    B = torch.randn(Bsz, K, N)
    C = torch.randn(Bsz, M, N)
    with torch.no_grad():
        cand.bias = ref.bias
    r = ref(A, B, C)
    o = cand(A, B, C)
    print("ref dtype", r.dtype, "cand dtype", o.dtype)
    print("max abs diff", (r.to(torch.int32) - o.to(torch.int32)).abs().max().item())
    print("match ratio", torch.equal(r, o.bool()) or (r.bool() == (o.to(torch.int32) != 0)).float().mean().item())
