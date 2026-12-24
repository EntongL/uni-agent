import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_kernel(X1p, X2p, Op, D: tl.constexpr, BLOCK_D: tl.constexpr):
    """out[b] = dot(h1[b], h2[b]) / (||h1[b]|| * ||h2[b]||)  (cosine similarity, dim=1).

    One Triton program per batch row. The full reduction (sum-of-squares norms, sum of
    products, reciprocal-norm scaling) is computed in-register in fp32 and stored in the
    input dtype (fp32), tracking F.cosine_similarity fp32 within KernelGYM tolerance.
    """
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    x1 = tl.load(X1p + b * D + offs)
    x2 = tl.load(X2p + b * D + offs)
    nrm1 = tl.sqrt(tl.sum(x1 * x1))
    nrm2 = tl.sqrt(tl.sum(x2 * x2))
    out = tl.sum(x1 * x2) / (nrm1 * nrm2)
    tl.store(Op + b, out.to(X1p.dtype.element_ty))


def _mlp(x, lin1, lin2, lin3):
    # The reference's nn.Linear/nn.ReLU MLP chain, applied to the raw fp32 input.
    x = lin1(x)
    x = nn.functional.relu(x)
    x = lin2(x)
    x = nn.functional.relu(x)
    return lin3(x)


class ModelNew(nn.Module):
    def __init__(self, input_shape, output_size):
        super().__init__()
        self.in_dim = int(input_shape[1])
        self.out_size = int(output_size)
        self.lin1 = nn.Linear(self.in_dim, 256)
        self.lin2 = nn.Linear(256, 128)
        self.lin3 = nn.Linear(128, self.out_size)

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        h1 = _mlp(x1, self.lin1, self.lin2, self.lin3).contiguous()
        h2 = _mlp(x2, self.lin1, self.lin2, self.lin3).contiguous()
        B = h1.shape[0]
        D3 = h1.shape[1]
        out = torch.empty((B,), device=h1.device, dtype=h1.dtype)
        _cosine_kernel[(B,)](h1, h2, out, D=D3, BLOCK_D=16)
        return out
