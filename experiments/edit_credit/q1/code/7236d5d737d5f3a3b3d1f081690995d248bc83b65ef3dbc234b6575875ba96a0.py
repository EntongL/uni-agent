import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_pow_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    EXPM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK * N

    bias = tl.load(b_ptr + offs_n).to(acc.dtype)
    acc = acc + bias[None, :]

    t = tl.math.tanh(acc)
    # exact integer power of the tanh output: e >= 0 integer.
    # Repeated multiply preserves IEEE sign and exactness of x**e (incl. 0.0/-0.0,
    # +inf, nan) for the bounded tanh range [-1, 1].
    p = tl.where(EXPM == 0, 1.0, t)
    for _i in tl.static_range(1, EXPM):
        p = p * t

    tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], p)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.exponent = exponent

        lin = nn.Linear(in_features, out_features)
        w = torch.empty((out_features, in_features), dtype=lin.weight.dtype,
                        device=lin.weight.device)
        b = torch.empty((out_features,), dtype=lin.bias.dtype, device=lin.bias.device)
        with torch.no_grad():
            w.copy_(lin.weight)
            b.copy_(lin.bias)
        self.register_buffer("w", w)
        self.register_buffer("b", b)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        BM, BN, BK = 64, 64, 64
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_tanh_pow_kernel[grid](
            x, self.w, self.b, y,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            EXPM=int(self.exponent),
        )
        return y


def _get_reference_model(init_inputs):
    in_features, out_features, exponent = init_inputs
    return nn.Sequential(
        nn.Linear(in_features, out_features),
        nn.Tanh(),
    )


if __name__ == "__main__":
    in_features, out_features, exponent = 128, 1024, 2
    x = torch.randn(64, 128)
    ref = _get_reference_model([in_features, out_features, exponent])
    refw = ref[0].weight.detach()
    refb = ref[0].bias.detach()
    model = ModelNew(in_features, out_features, exponent)
    model.w = refw
    model.b = refb
    y1 = ref(x) ** exponent
    y2 = model(x)
    print("torch.allclose:", torch.allclose(y1, y2, atol=1e-5))
    print("max abs diff:", (y1 - y2).abs().max().item())
