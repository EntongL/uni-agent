import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(
    A_ptr, B_ptr, C_ptr,
    batch, M, K, N,
    dim,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    COUNT_OVER_N: tl.constexpr,
    COUNT_OVER_M: tl.constexpr,
):
    """
    C_full[b, i, j] = sum_k A[b, i, k] * B[b, k, j]
    result = count_nonzero(C_full, dim=dim)
      dim==2 -> reduce over j (N)  -> shape (batch, M)
      dim==1 -> reduce over i (M)  -> shape (batch, N)
      dim==0 -> reduce over b      -> shape (M, N)   (cross-batch, atomic)
    """
    b = tl.program_id(0)
    i0 = tl.program_id(1)

    i_off = i0 * BM + tl.arange(0, BM)
    j_off = tl.arange(0, BN)
    k_off = tl.arange(0, BK)

    i_mask = i_off < M
    j_mask = j_off < N
    k_mask = k_off < K

    a_ptrs = A_ptr + b * M * K + i_off[:, None] * K + k_off[None, :]
    b_ptrs = B_ptr + b * K * N + k_off[:, None] * N + j_off[None, :]

    acc = tl.zeros((BM, BN), dtype=A_ptr.dtype.element_ty)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=i_mask[:, None] & k_mask[None, :], other=0.0)
        bmat = tl.load(b_ptrs, mask=k_mask[:, None] & j_mask[None, :], other=0.0)
        # a: (BM, BK), bmat: (BK, BN) -> outer multiply then sum over k
        prod = a[:, :, None] * bmat[None, :, :]  # (BM, BK, BN)
        acc += tl.sum(prod, 1)
        a_ptrs += BK
        b_ptrs += BK * N

    nz = (acc != 0).to(tl.int32)

    if COUNT_OVER_N:
        # reduce over j (axis 2) -> shape (batch, M)
        cnt = tl.sum(nz, 1)  # (BM,)
        c_ptrs = C_ptr + b * M + i_off
        tl.store(c_ptrs, cnt, mask=i_mask)
    elif COUNT_OVER_M:
        # reduce over i (axis 1) -> shape (batch, N)
        cnt = tl.sum(nz, 0)  # (BN,)
        c_ptrs = C_ptr + b * N + j_off
        tl.store(c_ptrs, cnt, mask=j_mask)
    else:
        # dim == 0 : reduce over batch. cross-batch atomic add of (BM, BN)
        c_ptrs = C_ptr + i_off[:, None] * N + j_off[None, :]
        tl.atomic_add(c_ptrs, nz, mask=i_mask[:, None] & j_mask[None, :])


def _next_pow2(x):
    x = max(1, int(x))
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        batch, M, K = x.shape
        N = y.shape[2]
        dim = self.dim

        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)

        dev = x.device

        if dim == 2:
            count_over_n = True
            count_over_m = False
            out_shape = (batch, M)
            C = torch.empty(out_shape, dtype=torch.int32, device=dev)
        elif dim == 1:
            count_over_n = False
            count_over_m = True
            out_shape = (batch, N)
            C = torch.empty(out_shape, dtype=torch.int32, device=dev)
        else:
            # dim == 0 : reduce over batch
            count_over_n = False
            count_over_m = False
            out_shape = (M, N)
            C = torch.zeros(out_shape, dtype=torch.int32, device=dev)

        grid = (batch, triton.cdiv(M, BM))
        _bmm_count_nonzero_kernel[grid](
            x, y, C,
            batch, M, K, N,
            dim,
            BM=BM, BN=BN, BK=BK,
            COUNT_OVER_N=count_over_n,
            COUNT_OVER_M=count_over_m,
        )
        return C


def get_inputs():
    tensor_a = torch.randn(2, 3, 4)
    tensor_b = torch.randn(2, 4, 5)
    return [tensor_a, tensor_b]


def get_init_inputs():
    tensor_shape = [2, 3, 4]
    dim = 2
    return [tensor_shape, dim]
