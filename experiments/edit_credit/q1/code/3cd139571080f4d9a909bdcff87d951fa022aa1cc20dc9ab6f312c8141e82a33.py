import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_and_reduce_kernel(logits_ptr, targets_ptr, loss_scalar_ptr,
                           N,
                           BLOCK_N: tl.constexpr):
    # Single kernel: compute BCE element-wise and reduce to mean
    _loss_acc = tl.zeros((BLOCK_N,), dtype=logits_ptr.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
        t = tl.load(targets_ptr + offs, mask=mask, other=0.0)
        # BCE with logits loss element-wise
        ax = tl.abs(x)
        elem_loss = tl.maximum(x, 0.0) - x * t + tl.log(1.0 + tl.exp(-ax))
        elem_loss = tl.where(mask, elem_loss, 0.0)
        _loss_acc += elem_loss
    total = tl.sum(_loss_acc)
    mean_loss = total / N
    tl.store(loss_scalar_ptr, mean_loss)


@triton.jit
def _glu_2d_kernel(inp_ptr, out_ptr,
                   M, K,
                   BM: tl.constexpr, BN: tl.constexpr):
    # inp: (M, 2*K), out: (M, K)
    # out[m, n] = inp[m, n] * sigmoid(inp[m, n + K])
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < K
    mask_2d = mask_m[:, None] & mask_n[None, :]

    # Load first half: inp[m, n]
    ptrs_x = inp_ptr + offs_m[:, None] * (2 * K) + offs_n[None, :]
    x = tl.load(ptrs_x, mask=mask_2d, other=0.0)

    # Load second half: inp[m, n + K]
    ptrs_g = inp_ptr + offs_m[:, None] * (2 * K) + (K + offs_n[None, :])
    g = tl.load(ptrs_g, mask=mask_2d, other=0.0)

    # GLU: x * sigmoid(g)
    result = x * tl.sigmoid(g)

    # Store: out[m, n]
    ptrs_out = out_ptr + offs_m[:, None] * K + offs_n[None, :]
    tl.store(ptrs_out, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, logits, targets, input_glu):
        batch_size = logits.shape[0]
        num_features = self.num_features
        N = logits.numel()
        device = logits.device
        dtype = logits.dtype

        # BCE With Logits Loss (reduction to scalar)
        BLOCK_N_BCE = 128
        loss_scalar = torch.empty((), device=device, dtype=dtype)
        _bce_and_reduce_kernel[(1,)](
            logits, targets, loss_scalar,
            N,
            BLOCK_N=BLOCK_N_BCE,
        )

        # GLU: input (batch_size, 2*num_features) -> output (batch_size, num_features)
        M = batch_size
        K = num_features
        BM = 16
        BN = 32
        grid_glu = (triton.cdiv(M, BM), triton.cdiv(K, BN))
        glu_out = torch.empty((M, K), device=device, dtype=input_glu.dtype)
        _glu_2d_kernel[grid_glu](
            input_glu, glu_out,
            M, K,
            BM=BM, BN=BN,
        )

        return loss_scalar, glu_out
