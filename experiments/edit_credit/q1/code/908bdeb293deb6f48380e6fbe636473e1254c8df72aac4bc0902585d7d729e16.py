import torch
import triton
import triton.language as tl


@triton.jit
def _linear_cat_add_kernel(
    x_ptr, w1_ptr, w2_ptr, b1_ptr, b2_ptr, out_ptr,
    M, N1, N2, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    n_off = pid_n * BN + offs_n
    n_mask = n_off < (N1 + N2)

    # The reference concatenates the two Linear outputs along dim=1, so the
    # first N1 output columns come from linear1 and the next N2 from linear2.
    # Index the two separate weight/bias tensors directly (no torch.cat staging)
    # by choosing, per output column, which base pointer and row stride to use.
    in1 = n_off < N1
    w_base = tl.where(in1, w1_ptr, w2_ptr)
    b_base = tl.where(in1, b1_ptr, b2_ptr)
    row = tl.where(in1, n_off, n_off - N1)
    stride = tl.where(in1, K, K + N1 * K)

    w_ptrs = w_base + row[:, None] * stride[:, None] + offs_k[None, :]
    x_ptrs = x_ptr + pid_m * K + offs_k[None, :]

    acc = tl.zeros((BN,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        x_tile = tl.load(x_ptrs, mask=k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(x_tile * w_tile, axis=1)
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(b_base + row, mask=n_mask, other=0.0)
    acc += b
    acc = acc * 2.0  # torch.add(x, x)

    out_ptrs = out_ptr + pid_m * (N1 + N2) + n_off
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
        N = N1 + N2
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        w1 = self.linear1.weight
        w2 = self.linear2.weight
        b1 = self.linear1.bias
        b2 = self.linear2.bias

        BN = 16
        BK = 16
        _linear_cat_add_kernel[(M, triton.cdiv(N, BN))](
            x, w1, w2, b1, b2, out,
            M, N1, N2, K,
            BN=BN, BK=BK,
        )
        return out
