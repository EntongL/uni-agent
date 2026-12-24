import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_row_inplace(x, N: tl.constexpr):
    # Fused in-place ReLU over one contiguous output row (tl.load / tl.store).
    offs = tl.arange(0, N)
    tl.store(x + offs, tl.maximum(tl.load(x + offs), 0.0))


@triton.jit
def _row_dot_cosine(x1p, x2p, out, B, N: tl.constexpr):
    # Fused per-row cosine similarity with the reference's no-normalization form
    # dot / (norm1 * norm2) (identical to F.cosine_similarity(x1,x2,dim=1) up to
    # last-ulp accumulation order). One program per batch row.
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    a = tl.load(x1p + r * N + offs)
    b = tl.load(x2p + r * N + offs)
    ab = tl.sum(a * b)
    na = tl.sqrt(tl.sum(a * a))
    nb = tl.sqrt(tl.sum(b * b))
    c = ab / (na * nb)
    c = tl.where((na == 0.0) | (nb == 0.0), 0.0, c)
    c = tl.minimum(tl.maximum(c, -1.0), 1.0)
    tl.store(out + r, c)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        # The reference applies the SAME shared nn.Sequential to both x1 and x2,
        # then F.cosine_similarity(dim=1). Keep one weight set shared by both inputs.
        lin1 = nn.Linear(input_shape[1], 256)
        lin2 = nn.Linear(256, 128)
        lin3 = nn.Linear(128, output_size)
        self.w1 = lin1.weight.detach().clone()
        self.b1 = lin1.bias.detach().clone()
        self.w2 = lin2.weight.detach().clone()
        self.b2 = lin2.bias.detach().clone()
        self.w3 = lin3.weight.detach().clone()
        self.b3 = lin3.bias.detach().clone()
        self.out_size = int(output_size)

    def forward(self, x1, x2):
        dev = x1.device
        B = int(x1.shape[0])
        N = self.out_size

        w1 = self.w1.to(dev); b1 = self.b1.to(dev)
        w2 = self.w2.to(dev); b2 = self.b2.to(dev)
        w3 = self.w3.to(dev); b3 = self.b3.to(dev)

        # Both inputs traverse the identical shared chain (same weights, same shapes):
        # Linear(512->256) -> ReLU -> Linear(256->128) -> ReLU -> Linear(128->out).
        # The earlier failure came from feeding x2 through w2 (in_features=256) instead
        # of w1 (in_features=512): the NPU Addmm rejected the mismatched k-axis (512 vs 256).
        z1 = F.linear(F.relu(F.linear(F.relu(F.linear(x1, w1, b1)), w2, b2)), w3, b3)
        z2 = F.linear(F.relu(F.linear(F.relu(F.linear(x2, w1, b1)), w2, b2)), w3, b3)
        z1 = z1.contiguous()
        z2 = z2.contiguous()

        out = torch.empty((B,), device=dev, dtype=z1.dtype)
        if x1.data_ptr() == x2.data_ptr():
            _row_dot_cosine[(B,)](z1, z1, out, B, N=N)
        else:
            _row_dot_cosine[(B,)](z1, z2, out, B, N=N)
        return out
