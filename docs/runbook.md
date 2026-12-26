# Operations Runbook — Single T4 LLM Serving

| Symptom | Likely Cause | Mitigation |
| :--- | :--- | :--- |
| **CUDA OOM on startup** | Previous process still holds VRAM or `gpu_memory_utilization` too high | Restart Colab runtime; lower `gpu_memory_utilization` to `0.85` or `max_model_len` to `1024`. |
| **Preemption spikes (`vllm:num_preemptions_total`)** | KV cache exhausted under bursty concurrency | Lower `MAX_IN_FLIGHT` at gateway (`429` shedding protects TTFT) or reduce `max_num_seqs`. |
| **High TTFT p99 on mixed prompts** | Long prefills blocking decode steps | Verify `--enable-chunked-prefill` is active; enable `--enable-prefix-caching` for RAG. |
| **Slow HF baseline vs vLLM** | Expected — static batching waits for longest sequence | Document exact delta in `benchmarks/results/summary_table.md`. |
| **BF16 / FA2 error on T4** | Unsupported Turing (`sm_75`) dtype or kernel | Ensure `--dtype float16` is explicitly set in config/CLI. |
| **Colab session disconnect** | Free-tier idle timeout | Mount Google Drive (`HF_HOME=/content/drive/MyDrive/hf_cache`) and write JSON outputs directly to Drive. |
