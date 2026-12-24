import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_prelu_kernel(X, W, OUT,
                        M, C, K,
                        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """
    X: (M, C, K) input tensor
    W: (C,) PReLU weights
    OUT: (M, C, K) output tensor
    For each element: out = x if x > 0 else W[c] * x
    where c is the channel index (dim 1).
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    # Each program handles a tile of BLOCK_M x BLOCK_K across all C channels
    # We loop over channels internally since C is small (3)
    m_start = pid_m * BLOCK_M
    k_start = pid_k * BLOCK_K

    for c in tl.range(0, C):
        # Load weights for this channel
        w_val = tl.load(W + c)

        # Compute offsets for this channel tile
        m_offsets = m_start + tl.arange(0, BLOCK_M)
        k_offsets = k_start + tl.arange(0, BLOCK_K)

        # 2D mask
        mask_m = m_offsets < M
        mask_k = k_offsets < K
        mask_2d = mask_m[:, None] & mask_k[None, :]

        # X layout: (M, C, K), so element [m, c, k] is at m*C*K + c*K + k
        x_ptrs = X + m_offsets[:, None] * (C * K) + c * K + k_offsets[None, :]
        x_vals = tl.load(x_ptrs, mask=mask_2d, other=0.0)

        # PReLU where: out = x if x > 0 else w * x
        result = tl.where(x_vals > 0, x_vals, w_val * x_vals)

        out_ptrs = OUT + m_offsets[:, None] * (C * K) + c * K + k_offsets[None, :]
        tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = num_parameters

    def forward(self, x):
        x_orig = x
        # x shape: (M, C, K) where C = num_parameters
        # But x could be 4D: (batch, C, H, W) -> reshape to (batch*?, C, H*W)
        # Actually input is (16, 3, 256, 256) so let's handle general case
        # PReLU with num_parameters applies along dim 1
        inp_shape = x.shape
        # Reshape to 3D: (M, C, K) where C = num_parameters
        # For 4D input (N, C, H, W): M=N, C=C, K=H*W
        if x.dim() == 4:
            N, C, H, W = x.shape
            x_3d = x.reshape(N, C, H * W)
            M, C_dim, K = N, C, H * W
        elif x.dim() == 3:
            x_3d = x
            M, C_dim, K = x.shape
        else:
            # Fallback: reshape to (-1, C, -1)
            C = self.num_parameters
            x_3d = x.reshape(-1, C, -1)
            M, C_dim, K = x_3d.shape

        out_3d = torch.empty_like(x_3d)
        w = self.prelu.weight  # shape (C,)

        BLOCK_M = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _where_prelu_kernel[grid](x_3d, w, out_3d, M, C_dim, K,
                                  BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)

        return out_3d.reshape(inp_shape)
