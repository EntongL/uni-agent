import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_t_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    HAS_BIAS,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Output is transposed: shape (out_features, batch_size)
    # out[oc, b] = softplus( sum_k x[b, k] * w[oc, k] + b[oc] )
    pid = tl.program_id(0)
    num_n = tl.cdiv(batch_size, BM)
    oc = pid // num_n
    b_start = (pid % num_n) * BM

    b_idx = b_start + tl.arange(0, BM)
    oc_idx = oc
    k_idx = tl.arange(0, BK)

    b_mask = b_idx < batch_size

    # x: (BM, BK)
    x_ptrs = x_ptr + b_idx[:, None] * in_features + k_idx[None, :]
    acc = tl.zeros((BM,), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, in_features, BK):
        x_tile = tl.load(x_ptrs, mask=b_mask[:, None], other=0.0)
        # w[oc, k]: (BK,)
        w_ptrs = w_ptr + oc_idx * in_features + k_idx
        w_tile = tl.load(w_ptrs)
        acc += tl.sum(x_tile * w_tile[None, :], axis=1)
        x_ptrs += BK
        k_idx += BK

    if HAS_BIAS:
        bias = tl.load(b_ptr + oc_idx)
        acc += bias

    # softplus: log(1 + exp(x))
    result = tl.log(1.0 + tl.exp(acc))

    # store transposed: out[oc, b]
    out_ptrs = out_ptr + oc_idx * batch_size + b_idx
    tl.store(out_ptrs, result, mask=b_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        out = torch.empty((self.out_features, batch_size), dtype=x.dtype, device=x.device)
        BM = 16
        BN = self.out_features
        BK = 32
        grid = (self.out_features * ((batch_size + BM - 1) // BM),)
        _linear_softplus_t_kernel[grid](
            x, self.linear.weight, self.linear.bias if self.has_bias else x,
            out,
            batch_size, self.in_features, self.out_features,
            self.has_bias,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
