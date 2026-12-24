import torch
import triton
import triton.language as tl


@triton.jit
def _linear_cat_add_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N1, N2, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    if pid_n < N1:
        w_base = w1_ptr
        b_base = b1_ptr
        n_off = pid_n * BN + offs_n
        n_mask = n_off < N1
        out_col = n_off
    else:
        w_base = w2_ptr
        b_base = b2_ptr
        n_off = (pid_n - N1) * BN + offs_n
        n_mask = n_off < N2
        out_col = N1 + n_off

    x_row = x_ptr + pid_m * K + offs_k
    w_col = w_base + n_off[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        k_off = k0 + offs_k
        k_mask = k_off < K
        x_tile = tl.load(x_row + k_off, mask=k_mask, other=0.0)
        w_tile = tl.load(w_col + k_off[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(x_tile[None, :] * w_tile, axis=1)

    b = tl.load(b_base + n_off, mask=n_mask, other=0.0)
    acc += b
    acc = acc * 2.0

    out_ptrs = out_ptr + pid_m * (N1 + N2) + out_col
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
        grid = (M, triton.cdiv(N1 + N2, BN))
        _linear_cat_add_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, N1, N2, K,
            BN=BN, BK=BK,
        )
        return out
