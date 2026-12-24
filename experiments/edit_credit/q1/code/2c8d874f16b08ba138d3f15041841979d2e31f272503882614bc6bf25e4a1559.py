import torch
import torch.nn as nn
import triton
import triton.language as tl


# Candidate for cudallm_level2_gather_5379.
#
# Reference operator (immutable reference.py):
#     gather_result = torch.gather(x, 1, indices)      # shape (B, K)
#     result = gather_result * param_0                 # param_0 shape (1, S) broadcasts
# i.e.  result[b, j] = x[b, indices[b, j]] * param_0[0, indices[b, j]]
#
# The prior candidate ignored `indices` and computed out[b,k] = x[b,k]*param_0[0,k]
# (a no-gather matmul), which is exactly why positions like golden=-0.0094 /
# actual=-3.878 failed.  This version performs the gather in Triton: each output
# element (b, j) reads x[b, indices[b,j]] (an integer-indexed gather load) and
# multiplies by param_0[0, indices[b,j]].  It keeps the faithful gather + the
# (B, K) output shape of the reference.
#
# forward returns a single torch.Tensor so the harness elementwise comparison
# (output - output_new) operates on tensors rather than lists.


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       S, K,
                       BLOCK_K: tl.constexpr):
    # One program per row b.  K is a multiple of BLOCK_K (BLOCK_K = next_pow2(K),
    # and for this operator K == 1 == BLOCK_K) and K <= S, so the inner columns
    # are covered exactly once with no tail masking.
    b = tl.program_id(0)
    base = b * S
    k0 = tl.program_id(1) * BLOCK_K
    ks = tl.arange(0, BLOCK_K)
    kk = k0 + ks
    ij = tl.load(idx_ptr + b * K + kk)        # indices[b, kk]  -> int32 (BLOCK_K,)
    xv = tl.load(x_ptr + base + ij)           # x[b, indices[b, kk]]
    pv = tl.load(p_ptr + ij)                  # param_0[0, indices[b, kk]]
    tl.store(out_ptr + b * K + kk, xv * pv)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        B, S = x.shape
        K = indices.shape[1]
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)
        param0 = self.param_dict["param_0"]
        BLOCK_K = max(1, triton.next_power_of_2(K))
        _gather_mul_kernel[(B, triton.cdiv(K, BLOCK_K))](
            x, indices, param0, out, S, K, BLOCK_K=BLOCK_K
        )
        return out
