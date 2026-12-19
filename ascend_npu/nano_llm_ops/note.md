
## 现有 ASR 项目目录

现有 ASR 代码和说明文件位于：

```bash
cd /home/HwHiAiUser/work/htw_hjh/asr
```

该路径用于查看现有项目。各自开发时，在自己的工作目录中维护代码和输出，避免多人同时修改同一份项目文件。

## 统一模型目录

所有人共用当前这一份模型资产，实际路径为：

```text
/home/HwHiAiUser/work/htw_hjh/asr/model/
├── dae/          # 分离模型配置和权重
├── nano/         # Fun-ASR-Nano-2512、Qwen3-0.6B 及 LoRA 权重
├── presence/     # 说话人检测与校准模型
└── nltk_data/    # NLTK 语言资源
```

模型目录约占 3.1 GiB，五个账号均已验证可读取 Nano 模型主文件。统一模型按只读方式使用，更新由管理员统一处理，不要自行覆盖、删除或重新下载到这个目录。

在个人代码中，将模型路径配置为上述绝对路径。也可以在当前终端中定义一个便于引用的变量：

```bash
export SHARED_MODEL_DIR=/home/HwHiAiUser/work/htw_hjh/asr/model
ls "$SHARED_MODEL_DIR"
```

`SHARED_MODEL_DIR` 只是这里约定的路径变量，程序不会自动读取；需要在代码或程序支持的模型参数中显式使用它。例如，现有 `scripts/run_assistant.py` 支持 `--model-root "$SHARED_MODEL_DIR"`。

如果个人项目要求在项目根目录存在 `model/`，可在自己的项目根目录、且尚不存在 `model` 文件或目录时，建立软链接：

```bash
ln -s /home/HwHiAiUser/work/htw_hjh/asr/model model
```

软链接只引用公共模型，不会复制权重。训练产生的新权重、模型转换结果和缓存应配置到自己的工作目录，避免程序写入公共模型目录。

## 内存与磁盘使用

多人共用模型文件可以节省磁盘空间；每人分别启动推理进程，通常仍会分别加载模型并占用内存及加速器资源。运行大任务前先协调，避免同时加载多个模型进程。

资源占用随时变化，登录后可运行以下命令查看当前状态：

```bash
free -h
df -h /home/HwHiAiUser/work
```

`free -h` 中的 `available` 表示估算可用内存，`df -h` 中的 `Avail` 表示剩余磁盘空间。避免每人复制模型，安装较大的依赖或下载数据前先检查剩余空间。

