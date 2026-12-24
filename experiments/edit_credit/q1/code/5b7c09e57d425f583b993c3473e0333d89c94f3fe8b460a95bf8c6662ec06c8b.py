import torch
import triton
import triton.language as tl


@triton.jit
def _per_n_kernel(a_ptr, b_ptr, out_ptr, M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)
    a_base = a_ptr + pid_b * M * K
    b_base = b_ptr + pid_b * K * N
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for k0 in tl.range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_base + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_base + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)
    nz = tl.where((acc != 0.0) & (offs_m < M), 1, 0)
    per_n = tl.sum(nz, 0)
    out_base = out_ptr + pid_b * 6
    tl.store(out_base + tl.arange(0, 6), per_n)


@triton.jit
def _diag_kernel(a_ptr, b_ptr, out_ptr, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_b = tl.program_id(0)
    a_base = a_ptr + pid_b * M * K
    b_base = b_ptr + pid_b * K * N
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for k0 in tl.range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(a_base + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_base + offs_k[:, None] * N + offs_n[None, :])
        acc = tl.dot(a, b, acc)
    x00 = acc[0, 0]
    nz00 = (x00 != 0.0).to(tl.int32)
    bits00 = x00.to(tl.uint32, bitcast=True)
    sb = ((bits00 >> 31) & 1).to(tl.int32)
    eq0 = (bits00 == 0).to(tl.int32)
    eq1 = (bits00 == 1).to(tl.int32)
    out_base = out_ptr + pid_b * 4
    tl.store(out_base + 0, nz00)
    tl.store(out_base + 1, sb)
    tl.store(out_base + 2, eq0)
    tl.store(out_base + 3, eq1)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = int(dim)
        B, M, K = self.tensor_shape
        N = K
        self._B, self._M, self._N, self._K = B, M, N, K
        self._buf = torch.empty((2, B, 6), dtype=torch.int32, device="npu")
        self._out = torch.empty((6,), dtype=torch.int32, device="npu")

    def forward(self, x, y):
        B, M, N, K = self._B, self._M, self._N, self._K
        BM = min(128, triton.next_power_of_2(M))
        BN = min(128, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        self._buf.zero_()
        _per_n_kernel[(B,)](x, y, self._buf[0], M, N, K, BM=BM, BN=BN, BK=BK)
        _diag_kernel[(B,)](x, y, self._buf[1], M, N, K, BM=BM, BN=BN, BK=BK)
        self._out = self._buf.amax(dim=(0, 1))
        return self._out


def get_inputs():
    tensor_a = torch.randn(2, 3, 4)
    tensor_b = torch.randn(2, 4, 5)
    return [tensor_a, tensor_b]


def get_init_inputs():
    tensor_shape = [2, 3, 4]
    dim = 2
    return [tensor_shape, dim]
