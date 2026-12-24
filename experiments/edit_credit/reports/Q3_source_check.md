部分可用

# Q3 第 0 项｜cudaLLM 题源可行性（第三轮修正）

同一批冻结 30 题，种子 `20261224`。可用 27/30，比例 0.900，95% 区间 [0.744, 0.965]。
可用口径：可参数化、至少 2 个缩放点且 CPU 通过（含最后一维非 2 的幂）、与评测池无精确重合、与 holdout_family 无族级重合。
可参数化 30/30，比例 1.000，95% 区间 [0.886, 1.000]。
CPU 参考原 shape 通过 30/30，缩放检查通过 29/30。
评测池精确重合 0，holdout_family 族级重合 2，观察题重合 0。与 27 道训练题重合 0，单列不进入结论。

生产 27B checkpoint 已在 cudaLLM 训练集上训练过。若后续用 cudaLLM 做训练题，Q6 必须从原始 Qwen3.8-27B 起步，并在论文中披露。
来源与许可只记录字段，不做判断。生产评测合并 formal-h2、klfix-h2、knee05。

parquet SHA-256 `f1e4cfb3d93087ca608e1cd8dc2322cc8e4af411ed88ca39e5d6f627a7e483fb`，行数 8028，data_source ['ascend_triton']，许可字段存在：False。

| instance_id | 可参数化 | 可用 | CPU 原 | CPU 缩放 | 精确重合 | 族级重合 | 观察题 | 27题重合 | 生产评测 episode |
|---|---|---|---|---|---|---|---|---|---:|
| cudallm/level1/add_sub | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/diag_embed_baddbmm_add | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/mul_KLDivLoss | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/normalize_sinc | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/meshgrid_arange_maximum | True | True | True | True | False | none | False | False | 8 |
| cudallm/level1/log_softmax_cross_entropy | True | True | True | True | False | none | False | False | 0 |
| cudallm/level2/relu_GLU | True | False | True | False | False | none | False | False | 8 |
| cudallm/level2/Bilinear_SELU | True | True | True | True | False | none | False | False | 16 |
| cudallm/level2/mean_KLDivLoss | True | True | True | True | False | none | False | False | 0 |
| cudallm/level2/BatchNorm2d_hardtanh_sum | True | True | True | True | False | none | False | False | 8 |
| cudallm/level2/repeat_interleave_argmin | True | True | True | True | False | none | False | False | 0 |
| cudallm/level2/index_select_log_softmax | True | True | True | True | False | none | False | False | 0 |
| cudallm/level3/mm_fmod | True | True | True | True | False | none | False | False | 25 |
| cudallm/level3/log_exp_Conv1d | True | False | True | True | False | conv | False | False | 0 |
| cudallm/level3/mm_mse_loss | True | True | True | True | False | none | False | False | 0 |
| cudallm/level3/einsum_normalize | True | True | True | True | False | none | False | False | 0 |
| cudallm/level3/scaled_dot_product_attention_median | True | True | True | True | False | none | False | False | 0 |
| cudallm/level3/softmax_multinomial_mm | True | True | True | True | False | none | False | False | 33 |
| cudallm/level1/repeat_interleave_GELU | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/linear_clip | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/MSELoss_std | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/neg_norm | True | True | True | True | False | none | False | False | 0 |
| cudallm/level1/ReLU_MaxPool2d | True | False | True | True | False | pool | False | False | 0 |
| cudallm/level1/KLDivLoss_log_softmax_softmax | True | True | True | True | False | none | False | False | 8 |
| cudallm/level2/Embedding_eq_3305 | True | True | True | True | False | none | False | False | 0 |
| cudallm/level2/add_Linear_kl_div_ones_like | True | True | True | True | False | none | False | False | 0 |
| cudallm/level2/Embedding_MSELoss | True | True | True | True | False | none | False | False | 32 |
| cudallm/level2/GroupNorm_diag | True | True | True | True | False | none | False | False | 0 |
| cudallm/level2/transpose_max | True | True | True | True | False | none | False | False | 8 |
| cudallm/level2/mean_softmax_2098 | True | True | True | True | False | none | False | False | 25 |
