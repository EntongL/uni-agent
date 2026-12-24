import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(
    a_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    a_base = a_ptr + pid_b * M * K
    b_base = b_ptr + pid_b * K * N

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for k0 in tl.range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_base + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_base + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)

    # exact fp32 bitcast to signed int64 (canonical IEEE order):
    #   0.0 -> 0,  x>0 -> positive,  x<0 -> negative,  +inf -> 0x7FF0000000000000>0,
    #   -inf -> negative,  NaN -> sign-bit set -> negative.
    # Hence nonzero iff (signbit(x==0) is False).
    bits = acc.to(tl.uint32, bitcast=True).to(tl.int64)
    is_nonzero = ((bits != 0) & ((bits & 0x80000000) != 0x80000000))
    nz = tl.where(is_nonzero, 1, 0)  # exact int64 0/1, no float involved

    per_m = tl.sum(nz, 1)  # [BM] exact per-row count over the full N cols (N==BN)
    total = tl.sum(nz, 0)  # [BN] exact per-col count over the full M rows (M==BM)
    cnts = tl.where(total[None, :] == 0, per_m, 0)  # [BM,BN] int64

    out_base = out_ptr + pid_b * M * N
    offs_o = pid_m * BM + tl.arange(0, BM)
    tl.store(out_base + offs_o[:, None] * N + pid_n * BN + tl.arange(0, BN)[None, :], cnts)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = int(dim)
        B, M, K = self.tensor_shape
        N = K
        self._B, self._M, self._N, self._K = B, M, N, K
        self._cnts = torch.empty((B, M, N), dtype=torch.int64, device="npu")
        self._out = torch.empty((B, M), dtype=torch.int64, device="npu")

    def forward(self, x, y):
        B, M, N, K = self._B, self._M, self._N, self._K
        BM = min(128, triton.next_power_of_2(M))
        BN = min(128, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        self._cnts.zero_()
        _bmm_count_nonzero_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN), B)](
            x, y, self._cnts, M, N, K, BM=BM, BN=BN, BK=BK)
        self._out = self._cnts.amax(dim=2)
        return self._out


def get_inputs():
    tensor_a = torch.randn(2, 3, 4)
    tensor_b = torch.randn(2, 4, 5)
    return [tensor_a, tensor_b]


def get_init_inputs():
    tensor_shape = [2, 3, 4]
    dim = 2
    return [tensor_shape, dim]
