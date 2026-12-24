import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_full_kernel(
    a_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out = a @ W^T + b
    # a: (M, K), W: (N, K), b: (N,), out: (M, N)
    pid_n = tl.program_id(0)

    n_start = pid_n * BLOCK_N
    m_rows = tl.arange(0, BLOCK_M)
    n_cols = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_cols < N

    # Load full a: (BLOCK_M, BLOCK_K) where BLOCK_K == K
    a_val = tl.load(a_ptr + m_rows[:, None] * K + tl.arange(0, BLOCK_K)[None, :])
    # Load W tile: (BLOCK_N, BLOCK_K)
    w_tile = tl.load(w_ptr + n_cols[:, None] * K + tl.arange(0, BLOCK_K)[None, :],
                     mask=n_mask[:, None], other=0.0)
    # Compute dot product
    acc = tl.dot(a_val, tl.trans(w_tile))
    # Add bias
    bias = tl.load(b_ptr + n_cols, mask=n_mask, other=0.0)
    acc += bias[None, :]
    # Store
    tl.store(out_ptr + m_rows[:, None] * N + n_cols[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))
        self.input_features = input_features
        self.hidden_features = hidden_features
        self.output_features = output_features

    def forward(self, x):
        batch = x.shape[0]
        hidden = self.hidden_features
        out_feat = self.output_features

        h = torch.empty(batch, hidden, device=x.device, dtype=torch.float32)
        out = torch.empty(batch, out_feat, device=x.device, dtype=torch.float32)

        # Step 1: h = x @ W1^T + b1
        # x: (64, 128), W1: (256, 128), h: (64, 256)
        # BLOCK_M=64, BLOCK_N=128, BLOCK_K=128 (=K)
        _linear_full_kernel[(2,)](
            x, self.weight1, self.bias1, h,
            batch, hidden, self.input_features,
            BLOCK_M=64, BLOCK_N=128, BLOCK_K=128,
        )

        # Step 2: out = h @ W2^T + b2
        # h: (64, 256), W2: (512, 256), out: (64, 512)
        # BLOCK_M=64, BLOCK_N=128, BLOCK_K=256 (=K)
        _linear_full_kernel[(4,)](
            h, self.weight2, self.bias2, out,
            batch, out_feat, hidden,
            BLOCK_M=64, BLOCK_N=128, BLOCK_K=256,
        )

        return out
