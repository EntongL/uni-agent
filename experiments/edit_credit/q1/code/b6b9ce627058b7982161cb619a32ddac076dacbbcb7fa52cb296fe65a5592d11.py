import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # x is (batch_size, in_features): x[m, k]
    # w is (out_features, in_features): w[n, k]
    # We compute: result[m, n] = sum_k x[m, k] * w[n, k] + bias[n]
    # Then softplus, then store transposed: out[n, m] = softplus(result[m, n])

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, in_features, BLOCK_K):
        # Load x tile: (BLOCK_M, BLOCK_K)
        x_tile = tl.load(x_ptr + offs_m[:, None] * in_features + (k + offs_k)[None, :])
        # Load w tile: (BLOCK_N, BLOCK_K), then transpose to (BLOCK_K, BLOCK_N)
        w_tile = tl.load(w_ptr + offs_n[:, None] * in_features + (k + offs_k)[None, :])
        # acc += x_tile @ w_tile.T  =>  (M,K) @ (K,N)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_n)
        acc += bias[None, :]

    # softplus: log(1 + exp(x))
    result = tl.log(1.0 + tl.exp(acc))

    # Store transposed: out[n, m]
    out_ptrs = out_ptr + offs_n[:, None] * batch_size + offs_m[None, :]
    tl.store(out_ptrs, result.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features
        weight = self.linear.weight
        bias = self.linear.bias if self.linear.bias is not None else weight

        out = torch.empty(out_features, batch_size, dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 32

        grid = (batch_size // BLOCK_M, out_features // BLOCK_N)
        _linear_softplus_kernel[grid](
            x, weight, bias, out,
            batch_size, in_features, out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            HAS_BIAS=self.linear.bias is not None,
        )
        return out
