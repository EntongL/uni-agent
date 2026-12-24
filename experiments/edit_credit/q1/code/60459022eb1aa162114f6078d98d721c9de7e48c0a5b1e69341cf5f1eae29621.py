import torch
import triton
import triton.language as tl


@triton.jit
def _linear_cat_add_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    n_off = pid_n * BN + offs_n
    n_mask = n_off < N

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

    out_ptrs = out_ptr + pid_m * N + n_off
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

        # Stage the two Linear weights/biases into one contiguous buffer so the
        # fused GEMM+cat+2x-add runs as a single kernel launch.
        w = torch.cat((self.linear1.weight, self.linear2.weight), dim=0)
        b = torch.cat((self.linear1.bias, self.linear2.bias), dim=0)

        BN = 16
        BK = 16
        _linear_cat_add_kernel[(M, triton.cdiv(N, BN))](
            x, w, b, out,
            M, N, K,
            BN=BN, BK=BK,
        )
        return out
