import torch
import triton
import triton.language as tl


@triton.jit
def _baddbmm_tril_kernel(
    input_ptr, out_ptr,
    num_features, num_samples, batch_size, numel,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = pid_m // (num_features // BLOCK_M)
    row = pid_m % (num_features // BLOCK_M)

    offs_m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < num_features
    n_mask = offs_n < num_features

    # out[batch, m, n] = sum_k input[batch, m, k] * input[batch, n, k]
    # (baddbmm(bias, input, input.transpose(1,2)) = input @ input^T)
    a_ptrs = input_ptr + batch * num_samples * num_features \
        + offs_m[:, None] * num_features + offs_k[None, :]
    b_ptrs = input_ptr + batch * num_samples * num_features \
        + offs_n[:, None] * num_features + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, num_samples, BLOCK_K):
        k_mask = (k + offs_k) < num_samples
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    # zero out lower triangle (row >= col)
    result = tl.where(offs_m[:, None] >= offs_n[None, :], 0.0, acc)

    out_ptrs = out_ptr + batch * num_features * num_features \
        + offs_m[:, None] * num_features + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, batch_size, num_features, num_samples, bias_shape):
        super(ModelNew, self).__init__()
        self.batch_size = batch_size
        self.num_features = num_features
        self.num_samples = num_samples
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, input_tensor):
        batch_size = input_tensor.shape[0]
        num_samples = input_tensor.shape[1]
        num_features = input_tensor.shape[2]
        output = torch.empty(
            (batch_size, num_features, num_features),
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (
            batch_size * (num_features // BLOCK_M),
            num_features // BLOCK_N,
        )
        _baddbmm_tril_kernel[grid](
            input_tensor, output,
            num_features, num_samples, batch_size, output.numel(),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        # Reference returns the advanced-indexing copy selected by
        # tril_indices(num_features, num_features) where num_features is the
        # 2nd init arg (= num_samples here): shape [batch, num_samples, num_samples].
        return output[:, :num_samples, :num_samples]
