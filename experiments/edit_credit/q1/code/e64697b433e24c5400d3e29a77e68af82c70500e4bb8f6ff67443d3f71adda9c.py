import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_sim_self_kernel(
    X_ptr,        # input tensor (M, K) contiguous
    IDX_ptr,      # index tensor (I,)
    OUT_ptr,      # output tensor (M,)
    M,            # number of rows
    K,            # number of columns in x
    I,            # number of indices
    x_stride_m,   # stride of x along dim 0
    x_stride_k,   # stride of x along dim 1
    BLOCK_I: tl.constexpr,
):
    pid_m = tl.program_id(0)
    # each program handles one row m
    m = pid_m

    # load indices
    offs_i = tl.arange(0, BLOCK_I)
    idx_mask = offs_i < I
    idx_vals = tl.load(IDX_ptr + offs_i, mask=idx_mask, other=0)

    # For each index, compute x[m, idx]
    # We need sum of squares of selected elements and the norm
    # cosine_sim(v, v) = dot(v,v) / (norm(v) * norm(v)) = 1.0 for nonzero v
    # But we compute it properly:
    # v_j = x[m, idx[j]]
    # dot = sum_j v_j * v_j = sum_j v_j^2
    # norm_a = sqrt(sum_j v_j^2)
    # norm_b = sqrt(sum_j v_j^2)
    # result = dot / (norm_a * norm_b) = sum_v2 / sum_v2 = 1.0 (if nonzero)
    # For zero vector, F.cosine_similarity returns 0.

    # Compute sum of v_j^2
    x_ptrs = X_ptr + m * x_stride_m + idx_vals.to(tl.int64) * x_stride_k
    v_vals = tl.load(x_ptrs, mask=idx_mask, other=0.0)
    v_sq = v_vals * v_vals
    sum_sq = tl.sum(v_sq, axis=0)

    # dot = sum_sq, norm_a * norm_b = sum_sq
    # result = sum_sq / sum_sq if sum_sq > 0 else 0
    # To match PyTorch behavior: cosine_similarity returns dot/(norm_a*norm_b+eps)
    # eps default is 1e-8
    eps = 1e-8
    norm_prod = sum_sq + eps  # norm_a * norm_b = sqrt(sum_sq) * sqrt(sum_sq) = sum_sq
    result = sum_sq / norm_prod

    tl.store(OUT_ptr + m, result)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.dim = dim
        self.index = index.detach()

    def forward(self, x):
        # x shape: (M, K) when dim=1
        # We need to handle the general case where dim is the select dimension
        # For this reference: dim=1, x is (M, K), index selects along K
        # index_select(x, 1, index) gives (M, I)
        # cosine_similarity along last dim gives (M,)

        x = x.contiguous()
        M = x.shape[0]
        K = x.shape[1]
        I = self.index.shape[0]
        self.index = self.index.to(x.device)

        out = torch.empty(M, device=x.device, dtype=x.dtype)

        # Ensure BLOCK_I is power of 2 >= I
        BLOCK_I = triton.next_power_of_2(I)

        grid = (M,)
        _cosine_sim_self_kernel[grid](
            x, self.index, out,
            M, K, I,
            x.stride(0), x.stride(1),
            BLOCK_I=BLOCK_I,
        )
        return out
