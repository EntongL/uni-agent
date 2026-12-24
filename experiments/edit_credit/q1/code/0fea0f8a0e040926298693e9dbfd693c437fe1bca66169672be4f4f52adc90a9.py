import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one batch element's pair of pool outputs
    # x shape: [batch, seq] = [128, 1024]
    # output shape: [128, 512]
    # For each output element j, out[batch, j] = (mish(x[batch, 2*j]) + mish(x[batch, 2*j+1])) / 2
    batch_idx = pid
    # Process all 512 output elements for this batch
    for j_start in range(0, 512, BLOCK):
        j_idx = j_start + tl.arange(0, BLOCK)
        mask = j_idx < 512
        # Load x[batch, 2*j] and x[batch, 2*j+1]
        x0 = tl.load(x_ptr + batch_idx * 1024 + 2 * j_idx, mask=mask, other=0.0)
        x1 = tl.load(x_ptr + batch_idx * 1024 + 2 * j_idx + 1, mask=mask, other=0.0)
        # mish: x * tanh(ln(1 + exp(x)))
        # Using: x * sigmoid(softplus(x)) where softplus(x) = ln(1 + exp(x))
        # mish(x) = x * tanh(softplus(x))
        # Alternative: x * (1 - 2 / (exp(2*softplus(x)) + 1))
        # Simpler: x * sigmoid(2 * softplus(x)) ... no
        # mish(x) = x * tanh(ln(1 + exp(x)))
        # tanh(a) = (exp(a) - exp(-a)) / (exp(a) + exp(-a))
        # Let's use: softplus = log(1 + exp(x)), then tanh(softplus)
        # For numerical stability: softplus(x) = max(x,0) + log(1 + exp(-|x|))
        sp0 = tl.maximum(x0, 0) + tl.log(1 + tl.exp(-tl.abs(x0)))
        sp1 = tl.maximum(x1, 0) + tl.log(1 + tl.exp(-tl.abs(x1)))
        # tanh(sp) = 2 * sigmoid(2*sp) - 1
        mish0 = x0 * (2 * tl.sigmoid(2 * sp0) - 1)
        mish1 = x1 * (2 * tl.sigmoid(2 * sp1) - 1)
        result = (mish0 + mish1) / 2
        tl.store(out_ptr + batch_idx * 512 + j_idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        out = torch.empty((batch, x.shape[1] // 2), dtype=x.dtype, device=x.device)
        _mish_avgpool1d_kernel[(batch,)](x, out, batch, BLOCK=128)
        return out
