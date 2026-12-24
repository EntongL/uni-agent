import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_prelu_row_kernel(X_ptr, W_ptr, OUT_ptr,
                                    N,
                                    BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    # Load row: [BLOCK_N]
    x_row = tl.load(X_ptr + row_idx * N + offs_n, mask=mask_n, other=float('-inf'))

    # Softmax along the row
    m = tl.max(x_row, axis=0)
    e = tl.exp(x_row - m)
    # Zero out padded positions for sum
    e_masked = tl.where(mask_n, e, 0.0)
    s = tl.sum(e_masked, axis=0)
    softmax_row = e / s

    # Load PReLU weights: [BLOCK_N]
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=1.0)

    # PReLU activation: elementwise with per-feature weight
    activated = tl.where(softmax_row > 0.0, softmax_row, softmax_row * w)

    # Store result row
    tl.store(OUT_ptr + row_idx * N + offs_n, activated, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.num_classes = num_classes
        self.num_prelu_features = num_prelu_features
        prelu_mod = nn.PReLU(num_prelu_features)
        self.prelu_weight = prelu_mod.weight

    def forward(self, x):
        M, N = x.shape
        x_contig = x if x.is_contiguous() else x.contiguous()
        out = torch.empty((M, N), device=x_contig.device, dtype=x_contig.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _fused_softmax_prelu_row_kernel[grid](x_contig, self.prelu_weight, out, N,
                                              BLOCK_N=BLOCK_N)
        return out
