Search-R1 8卡 fresh 训练实验产物打包 (2026-12-02)
实验: nq-search-r1-grpo-qwen2.5-3b-em-8gpu-reviewed
- 2026-11-30 22:15 启动, 8x H800, Qwen2.5-3B GRPO (seed=42, KV 0.8, 1005 步目标)
- step 375 正常, step 376 数值崩溃 (ratio NaN 污染全部权重), 实际跑至 step 459
- 2026-12-02 12:03 OOM 死亡, 守护 fresh 重启 2 次无效, 已全部停止
tensorboard/events...1543296.0 : 主曲线 step 1-459 (含完整崩坏段)
tensorboard/fresh_retry_bak/   : 12-02 两次失败重启的 event (仅 1-11 步)
logs/fresh_reviewed_wrapper.log: 完整训练输出 (含 459 步 metrics + OOM 堆栈), 多实例 append
logs/*_fresh.log               : 最后一次 fresh 实例日志 (被覆盖后仅存重试段)
logs/retrieval_8010_v4.log     : 检索服务日志 (8010, e5+wiki-18 Flat)
