import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_layer_norm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr, M, N, K, eps,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0)
    n_offs = tl.arange(0, BN)
    n_mask = n_offs < N

    acc = tl.zeros((BN,), dtype=w_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        k_offs = k0 + tl.arange(0, BK)
        k_mask = k_offs < K
        a = tl.load(x_ptr + row * K + k_offs, mask=k_mask, other=0.0)
        w = tl.load(w_ptr + n_offs[:, None] * K + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(w * a[None, :], axis=1)

    bias = tl.load(b_ptr + n_offs, mask=n_mask, other=0.0)
    y = acc + bias
    mean = tl.sum(y) / N
    yc = tl.where(n_mask, y - mean, 0.0)
    var = tl.sum(yc * yc) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    out = yc * rstd
    tl.store(out_ptr + row * N + n_offs, out.to(out_ptr.dtype.element_ty), mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            n = layer.out_features
            k = x.shape[1]
            m = x.shape[0]
            out = torch.empty((m, n), dtype=x.dtype, device=x.device)
            _linear_layer_norm_kernel[(m,)](
                x, layer.weight, layer.bias, out, m, n, k, 1e-5,
                BM=1, BN=triton.next_power_of_2(n), BK=triton.next_power_of_2(k),
            )
            x = out
        return x
