# 动态排队与自动合并

`dynamic_queue.py` 是全双工行为标注的常驻调度器。它把每个四卡单元作为一个 slot，在单元上启动两个 Qwen worker（两个完整模型副本共享四张 GPU），轮询任务完成状态，并把通过 JSON 校验的结果原子合并到：

`/fdd_data/ap3/machines/obed_4gpu_2/final_annotation_results/activity_results`

调度器使用 8 台 `10.120.*` 机器的 root/`benchmark` 登录。每台机器的本地目录为 `/data/annotator_sz_run`，模型从共享路径读取；机器上的 `test_load.py` 常驻基线进程只占约 3 GB/GPU，调度器不会把它误判为标注任务，也不会终止它。启动命令明确设置 `CUDA_VISIBLE_DEVICES=0,1,2,3`，因此每台机器是一个四卡 slot、两个 worker。

这些机器的 oneday 环境缺少 `accelerate` 时，已在各机用该环境安装到 root user site；`device_map=auto` 依赖它把每个模型副本铺到四张卡。

队列中当前等待的任务是 `magicdata_chinese`、`open_yap_sample`、`oto_141`、`oto_task_20`、`oto_task_v2`。已经在旧节点运行的 `fisher_english`、`open_yap_1k`、`oto_280`、`oto_turn_104`、`seamless_fd` 会作为外部任务被轮询，不会重复提交；它们完成后同样自动拉回并合并。已完成的 basic-conversations 和 magicdata English 结果会跳过。

运行方式：

```bash
cd /fdd_data/ap3/machines/obed_4gpu_2/annotator-sz
setsid -f python run_scripts/dynamic_queue.py \
  --key /root/.ssh/21.91.249.133_rsa \
  > /tmp/duplex_dynamic_queue.log 2>&1
```

日志在 `/tmp/duplex_dynamic_queue.log`。每次下载先写入 `.part` 文件，确认是包含 `speeches` 的完整 JSON 后才 `os.replace`，所以 activity_results 不会出现半文件。调度器会持续到全部目标结果存在后自动退出；重复启动也会跳过已有结果。
