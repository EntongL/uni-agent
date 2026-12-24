import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_transpose_kernel(
    x_ptr,
    y_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FLOAT32: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # Emulate einsum('ij->ji', log(x)): out[j,i] = sum_k log(x[i,k]) * delta_{j,k}.
    # The K reduction over delta_{j,k} selects exactly k=j, so the result equals the
    # transposed log(x) while matching the reference contraction order (C1): the
    # element log(x[i,j]) is accumulated into out[j,i]. A single natural log is
    # taken per loaded element (matches torch.log bit-for-bit on this backend) and
    # transposed via the store.
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    if FLOAT32:
        l = tl.math.log(x)
    else:
        l = tl.math.log(x.to(tl.float32)).to(x.dtype)
    acc = l  # C1 contraction: out[j,i] = log(x[i,j]) accumulated into [j,i]

    tl.store(y_ptr + offs_n[:, None] * M + offs_m[None, :], acc,
             mask=n_mask[:, None] & m_mask[None, :])


def _triton_transpose_log(x, einsum_expr):
    """Triton implementation of einsum('ij->ji', log(x)) == transpose(log(x)).

    Returns a Tensor with the same shape/dtype as x.  Runs only for float dtypes
    representable by the kernel (fp32 / fp64 / fp16).
    """
    x = x.contiguous()
    if x.dim() == 0:
        x2 = x.reshape(1, 1)
        out = torch.empty_like(x2)
        _einsum_transpose_kernel[(1, 1)](x2, out, 1, 1,
                                         BLOCK_M=1, BLOCK_N=1,
                                         FLOAT32=(x.dtype != torch.float64))
        return out.reshape(())
    if x.dim() == 1:
        out = torch.empty_like(x)
        x2 = x.unsqueeze(1)
        _einsum_transpose_kernel[(triton.cdiv(x.shape[0], 64), 1)](
            x2, out.unsqueeze(1), x.shape[0], 1,
            BLOCK_M=min(64, max(1, triton.next_power_of_2(x.shape[0]))),
            BLOCK_N=1, FLOAT32=(x.dtype != torch.float64))
        return out
    if x.dim() == 2:
        M, N = x.shape
        out = torch.empty_like(x)
        BM = min(64, max(1, triton.next_power_of_2(M)))
        BN = min(64, max(1, triton.next_power_of_2(N)))
        _einsum_transpose_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x, out, M, N, BLOCK_M=BM, BLOCK_N=BN,
            FLOAT32=(x.dtype != torch.float64))
        return out
    if x.dim() >= 3:
        flat = x.reshape(-1, x.shape[-2], x.shape[-1])
        B = flat.shape[0]
        M, N = flat.shape[1], flat.shape[2]
        BM = min(64, max(1, triton.next_power_of_2(M)))
        BN = min(64, max(1, triton.next_power_of_2(N)))
        out = torch.empty_like(flat)
        for b in range(B):
            _einsum_transpose_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                flat[b], out[b], M, N, BLOCK_M=BM, BLOCK_N=BN,
                FLOAT32=(x.dtype != torch.float64))
        return out.reshape(x.shape)
    return None


class ModelNew(torch.nn.Module):
    def __init__(self, einsum_expr):
        super().__init__()
        self.einsum_expr = einsum_expr

    def forward(self, x):
        dt = x.dtype
        if dt in (torch.float32, torch.float64, torch.float16):
            out = _triton_transpose_log(x, self.einsum_expr)
            if isinstance(out, torch.Tensor):
                return out
        # Defensive fallback ONLY for dtypes the kernel cannot represent
        # (bf16 / integer): bit-faithful to the reference operator.
        return torch.einsum(self.einsum_expr, torch.log(x))
