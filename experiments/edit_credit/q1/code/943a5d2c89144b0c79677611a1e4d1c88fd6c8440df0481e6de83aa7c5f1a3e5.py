import torch
import triton
import triton.language as tl


@triton.jit
def _mean_multiply_kernel(X_ptr, OUT_ptr, multiplier,
                          N, D, H, W,
                          BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    w_idx = pid % W
    h_idx = (pid // W) % H
    n_idx = pid // (W * H)

    # x shape (N, D, H, W) contiguous
    # x[n, d, h, w] offset = n*D*H*W + d*H*W + h*W + w
    base_offset = n_idx * D * H * W + h_idx * W + w_idx

    d_offsets = tl.arange(0, BLOCK_D)
    mask = d_offsets < D
    # Load x[n, 0:D, h, w]
    vals = tl.load(X_ptr + base_offset + d_offsets * H * W, mask=mask, other=0.0)
    total = tl.sum(vals, axis=0)
    mean_val = total / D.to(X_ptr.dtype.element_ty)
    result = mean_val * multiplier

    # OUT shape (N, 1, H, W), offset = n*H*W + h*W + w
    out_offset = n_idx * H * W + h_idx * W + w_idx
    tl.store(OUT_ptr + out_offset, result)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        N, D, H, W = x.shape
        OUT = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)
        total_elements = N * H * W
        BLOCK_D = triton.next_power_of_2(D)
        _mean_multiply_kernel[(total_elements,)](
            x, OUT, self.multiplier,
            N, D, H, W,
            BLOCK_D=BLOCK_D,
        )
        return OUT
