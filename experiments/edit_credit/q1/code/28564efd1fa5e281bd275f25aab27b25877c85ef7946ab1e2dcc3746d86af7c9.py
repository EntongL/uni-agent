import torch
import triton
import triton.language as tl


@triton.jit
def _linear_cat_add_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K, out_stride, out_col0,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    n_off = pid_n * BN + offs_n
    n_mask = n_off < N
    out_col = out_col0 + n_off

    # x tile: (1, BK)  -> x[m, k0 + offs_k]
    x_ptrs = x_ptr + pid_m * K + offs_k[None, :]
    # w tile: (BN, BK) -> W[n, k0 + offs_k]
    w_ptrs = w_ptr + n_off[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        x_tile = tl.load(x_ptrs, mask=k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(x_tile * w_tile, axis=1)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(b_ptr + n_off, mask=n_mask, other=0.0)
    acc += b
    acc = acc * 2.0

    out_ptrs = out_ptr + pid_m * out_stride + out_col
    tl.store(out_ptrs, acc, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim1, output_dim2, dim):
        super().__init__()
        self.linear1 = torch.nn.Linear(input_dim, output_dim1)
        self.linear2 = torch.nn.Linear(input_dim, output_dim2)
        self.dim = dim
        self.input_dim = input_dim
        self.output_dim1 = output_dim1
        self.output_dim2 = output_dim2

    def forward(self, x):
        M, K = x.shape
        N1 = self.output_dim1
        N2 = self.output_dim2
        out = torch.empty((M, N1 + N2), device=x.device, dtype=x.dtype)

        w1 = self.linear1.weight
        b1 = self.linear1.bias
        w2 = self.linear2.weight
        b2 = self.linear2.bias

        BN = 16
        BK = 16
        _linear_cat_add_kernel[(M, triton.cdiv(N1, BN))](
            x, w1, b1, out,
            M, N1, K, N1 + N2, 0,
            BN=BN, BK=BK,
        )
        _linear_cat_add_kernel[(M, triton.cdiv(N2, BN))](
            x, w2, b2, out,
            M, N2, K, N1 + N2, N1,
            BN=BN, BK=BK,
        )
        return out
