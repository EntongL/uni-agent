import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_prod_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_K: tl.constexpr,
):
    # x shape (M, N, K), out[m, n] = prod over k of x[m, n, k]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    k_offsets = tl.arange(0, BLOCK_K)
    k_mask = k_offsets < K

    x_vals = tl.load(x_ptr + (pid_m * N + pid_n) * K + k_offsets, mask=k_mask, other=1.0)

    # Compute product: handle zeros and negatives
    # sign_product = product of signs; if any zero, result is 0
    is_zero = (x_vals == 0.0).to(tl.float32)
    has_zero = tl.sum(is_zero, axis=0)
    abs_vals = tl.abs(x_vals)
    # Replace zeros with 1 for log computation
    safe_vals = tl.where(abs_vals == 0.0, 1.0, abs_vals)
    log_sum = tl.sum(tl.log(safe_vals), axis=0)
    # sign: +1 or -1; product of signs = (-1)^(number of negatives)
    neg_count = tl.sum(tl.where(x_vals < 0, 1.0, 0.0), axis=0)
    sign = tl.where((neg_count % 2) > 0, -1.0, 1.0)
    result = tl.exp(log_sum) * sign
    result = tl.where(has_zero > 0, 0.0, result)

    tl.store(out_ptr + pid_m * N + pid_n, result)


class ModelNew(nn.Module):
    def __init__(self, dimension_to_transpose: int, dim_size: int):
        super(ModelNew, self).__init__()
        self.dimension_to_transpose = dimension_to_transpose
        self.dim_size = dim_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_K = triton.next_power_of_2(K)
        grid = (M, N)
        _transpose_prod_kernel[grid](
            x, out, M, N, K,
            BLOCK_K=BLOCK_K,
        )
        return out
