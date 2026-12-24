import torch
import torch.nn as nn
import triton
import triton.language as tl


# DIAGNOSTIC: GEMM terms are zeroed; only bias + ReLU + clamp are exercised.
#   h  = clamp(b1)          (linear1 bias, no weights, ReLU skipped)
#   out = clamp(b2)         (linear2 bias, no weights)
# If this matches the reference, bias/return/clamp are correct and the GEMM
# matmul is the sole source of error.
@triton.jit
def _bias_clamp_kernel(
    B_ptr, Out_ptr,
    M, N,
    clamp_min, clamp_max,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    b = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    val = tl.minimum(tl.maximum(b[None, :], clamp_min), clamp_max)
    out_ptrs = Out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, val.to(Out_ptr.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = x.contiguous()
        dtype = x.dtype
        lin1 = self.module_dict["linear1"]
        lin2 = self.module_dict["linear2"]
        b1 = lin1.bias.contiguous()
        b2 = lin2.bias.contiguous()

        M = x.shape[0]
        N1 = lin1.weight.shape[0]  # out_features
        N2 = lin2.weight.shape[0]  # in_features

        out = torch.empty((M, N2), device=x.device, dtype=dtype)

        BM, BN = 64, 64
        _bias_clamp_kernel[(triton.cdiv(M, BM), triton.cdiv(N2, BN))](
            b2, out, M, N2, self.clamp_min, self.clamp_max,
            BM=BM, BN=BN,
        )
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    in_features = 128
    out_features = 256
    batch_size = 128
    clamp_min = 0.0
    clamp_max = 1.0
    module_dict = {
        "linear1": nn.Linear(in_features, out_features),
        "relu": nn.ReLU(),
        "linear2": nn.Linear(out_features, in_features),
    }
    ref = torch.nn.Sequential(module_dict["linear1"], module_dict["relu"], module_dict["linear2"])
    x = torch.randn(batch_size, in_features)
    ref_out = torch.clamp(ref(x), min=clamp_min, max=clamp_max)
    cand = ModelNew(in_features, out_features, clamp_min, clamp_max, module_dict)
    out = cand(x)
    print("max abs diff:", (ref_out - out).abs().max().item())
