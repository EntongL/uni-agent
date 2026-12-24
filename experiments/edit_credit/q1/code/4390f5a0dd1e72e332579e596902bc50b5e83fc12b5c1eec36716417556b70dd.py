import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    C, M, W, K, S, P,
    BLOCK_W: tl.constexpr,
):
    # Each program computes a (batch, output-channel, W-tile) block.
    b = tl.program_id(0)
    oc = tl.program_id(1)
    w0 = tl.program_id(2) * BLOCK_W

    w_offs = tl.arange(0, BLOCK_W)
    in_mask = (w0 + w_offs) < W

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for c in range(0, C):
        for k in range(0, K):
            xp = x_ptr + ((b * C + c) * W)
            wp = w_ptr + (oc * C * K + c * K + k)
            base = w0 + w_offs - P - k
            mask = in_mask & (base >= 0) & (base < W)
            x = tl.load(xp + base, mask=mask, other=0.0).to(tl.float32)
            wt = tl.load(wp)
            acc += x * wt

    bias = tl.load(b_ptr + oc)
    y = (acc + bias).to(y_ptr.dtype.element_ty)

    yp = y_ptr + ((b * M + oc) * W) + (w0 + w_offs)
    tl.store(yp, y, mask=in_mask)


def _conv1d(x, conv, B, C, M, W, K, S, P):
    # weight shape [M, C, K], bias [M]
    w = conv.weight.contiguous()
    b = conv.bias.contiguous()
    xc = x.contiguous()
    y = torch.empty((B, M, W), dtype=x.dtype, device=x.device)
    BLOCK_W = 32
    grid = (B, M, triton.cdiv(W, BLOCK_W))
    _conv1d_kernel[grid](
        xc, w, b, y, C, M, W, K, S, P, BLOCK_W=BLOCK_W,
    )
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)
        B, C, W = x.shape
        c1 = self.transpose
        c2 = self.conv1d
        x1 = _conv1d(x, c1, B, C, c1.out_channels, W, c1.kernel_size[0], c1.stride[0], c1.padding[0])
        x2 = _conv1d(x1, c2, B, c1.out_channels, c2.out_channels, W, c2.kernel_size[0], c2.stride[0], c2.padding[0])
        return x2
