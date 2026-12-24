import torch
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_hardtanh_logsumexp_kernel(
    X_ptr, OUT_ptr,
    MN, MK,
    ALPHA: tl.constexpr, BETA: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    row_start = X_ptr + pid_m * MK

    # Load the entire row in one block (MK is small, e.g. 128)
    k_offsets = tl.arange(0, BLOCK_K)
    mask_k = k_offsets < MK
    x = tl.load(row_start + k_offsets, mask=mask_k, other=float('-inf'))

    # hardsigmoid: relu6(x + 3) / 6
    x_hs = tl.maximum(tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0), 0.0) / 6.0

    # hardtanh: clamp to [ALPHA, BETA]
    x_ht = tl.maximum(tl.minimum(x_hs, BETA), ALPHA)

    # logsumexp along the row
    m = tl.max(x_ht, axis=0)
    # Handle case where m is -inf (shouldn't happen with valid data)
    m_safe = tl.where(m == float('-inf'), 0.0, m)
    sum_exp = tl.sum(tl.exp(x_ht - m_safe), axis=0)
    result = m_safe + tl.log(sum_exp)

    out_ptr = OUT_ptr + pid_m
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6
        self.MN = size[0]
        self.MK = size[1]

    def forward(self, x):
        MN = x.shape[0]
        MK = x.shape[1]
        out = torch.empty((MN,), device=x.device, dtype=x.dtype)
        BLOCK_K = triton.next_power_of_2(MK)
        _hardsigmoid_hardtanh_logsumexp_kernel[(MN,)](
            x, out,
            MN, MK,
            ALPHA=self.alpha, BETA=self.beta,
            BLOCK_K=BLOCK_K,
        )
        return out
