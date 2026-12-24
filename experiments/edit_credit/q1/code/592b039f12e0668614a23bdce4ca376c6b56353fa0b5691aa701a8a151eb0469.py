import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (from reference):
#   x        : (batch_size, input_dim)
#   indices  : (batch_size, num_indices)   int, values in [0, input_dim)
#   multiplier: (num_indices,)
#   out[b, j] = x[b, indices[b, j]] * multiplier[j]
#
# Output shape: (batch_size, num_indices)


@triton.jit
def _gather_mul_kernel(
    x_ptr,          # *x : (B, D)
    idx_ptr,        # *indices : (B, K)
    mul_ptr,        # *multiplier : (K,)
    out_ptr,        # *out : (B, K)
    B, D, K,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < K

    idx = tl.load(idx_ptr + b * K + k_off, mask=k_mask, other=0)
    xv = tl.load(x_ptr + b * D + idx, mask=k_mask, other=0.0)
    mv = tl.load(mul_ptr + k_off, mask=k_mask, other=0.0)

    res = xv * mv
    tl.store(out_ptr + b * K + k_off, res, mask=k_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        # input_size is a tuple/list (batch, dim); keep scalar attrs for grid.
        if torch.is_tensor(input_size):
            self.B = int(input_size.shape[0]) if input_size.dim() else int(input_size)
            self.D = int(input_size.shape[1]) if input_size.dim() > 1 else 1
        else:
            seq = list(input_size)
            self.B = int(seq[0])
            self.D = int(seq[1])
        self.K = int(num_indices) if not torch.is_tensor(num_indices) else int(num_indices.numel())
        self.multiplier = nn.Parameter(torch.randn(multiplier_size))

    def forward(self, x, indices):
        B, D = x.shape
        K = indices.shape[1]
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(max(1, K))
        grid = (B,)
        _gather_mul_kernel[grid](
            x, indices, self.multiplier, out,
            B, D, K,
            BLOCK_K=BLOCK_K,
        )
        return out
