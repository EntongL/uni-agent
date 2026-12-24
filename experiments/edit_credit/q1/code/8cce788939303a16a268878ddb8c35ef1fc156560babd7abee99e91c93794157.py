import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_kernel(X, OUT, clip_min, clip_max, n_elements,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    sigmoid_x = 1.0 / (1.0 + tl.exp(-x))
    silu_x = x * sigmoid_x
    # clip
    silu_x = tl.maximum(silu_x, clip_min)
    silu_x = tl.minimum(silu_x, clip_max)
    tl.store(OUT + offsets, silu_x, mask=mask)


@triton.jit
def _gemm_kernel(A, B, C, bias,
                 M, N, K,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # A is (M, K), B is (N, K) [weight matrix], C is (M, N), bias is (N,)
    # C = A @ B^T + bias
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        rk_mask = rk < K

        # Load A tile: (BLOCK_M, BLOCK_K)
        a_ptrs = A + rm[:, None] * K + rk[None, :]
        a_mask = rm_mask[:, None] & rk_mask[None, :]
        a_tile = tl.load(a_ptrs, mask=a_mask, other=0.0)

        # Load B tile: (BLOCK_N, BLOCK_K) -> we need B^T so (BLOCK_K, BLOCK_N)
        b_ptrs = B + rn[None, :] * K + rk[:, None]
        b_mask = rn_mask[None, :] & rk_mask[:, None]
        b_tile = tl.load(b_ptrs, mask=b_mask, other=0.0)

        acc = tl.dot(a_tile, b_tile, acc)

    # Add bias
    bias_vals = tl.load(bias + rn, mask=rn_mask, other=0.0)
    acc += bias_vals[None, :]

    # Store C
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    c_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.input_features = input_features
        self.output_features = output_features
        self.clip_min = clip_min
        self.clip_max = clip_max
        # Initialize weight and bias like nn.Linear
        in_f = input_features
        out_f = output_features
        weight = torch.empty(out_f, in_f, dtype=torch.float32)
        nn.init.kaiming_uniform_(weight, a=5**0.5)
        bias = torch.empty(out_f, dtype=torch.float32)
        fan_in = in_f
        bound = 1 / (fan_in ** 0.5)
        nn.init.uniform_(bias, -bound, bound)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    def forward(self, x):
        x_orig = x
        M, K = x_orig.shape  # batch_size, input_features
        N = self.output_features

        device = x_orig.device
        dtype = x_orig.dtype

        # Step 1: SiLU + clip elementwise
        silu_out = torch.empty_like(x_orig)
        total_elements = M * K
        BLOCK_SIZE_EW = 1024
        grid_ew = triton.cdiv(total_elements, BLOCK_SIZE_EW)
        _silu_clip_kernel[(grid_ew,)](
            x_orig, silu_out,
            self.clip_min, self.clip_max,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE_EW,
        )

        # Step 2: GEMM: C = silu_out @ weight^T + bias
        C = torch.empty(M, N, device=device, dtype=dtype)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid_gemm = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gemm_kernel[grid_gemm](
            silu_out, self.weight, C, self.bias,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        return C
