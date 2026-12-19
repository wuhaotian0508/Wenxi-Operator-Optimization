#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基础测试框架（唤醒 + 识别）。

入口参数：
  --config      配置文件路径（JSON，可选），加载后放入全局 CONFIG，供 load_model/infer_model 读取
  --data-root   数据集根目录，用于把 test.json 里的相对音频路径拼成绝对路径
  --test-json   测试集描述文件（JSONL，每行一条；也兼容顶层 JSON 数组）
  --model-path  模型路径
  --device      推理设备，如 cpu / cuda:0 / npu:0
  -o/--output   输出 result.json 路径
  --profile     额外统计 load_model 后的内存/显存及 avg_dur。无论是否开启，都会输出
                batch=1 全测试集累计推理秒数 duration。

流程：
  1. 解析参数、加载配置
  2. 读取 test.json → 样本列表
  3. model = load_model(model_path, device)；若 --profile，统计 cpu_mem / gpu_mem
  4. 逐条：把样本中的音频路径解析为绝对路径 → content = infer_model(model, device, sample)，
     在加速器同步的计时边界内累加推理耗时
  5. 写出 results/final_cer/duration；若 --profile，再写 avg_dur/cpu_mem/gpu_mem

用户需实现两个接口：load_model 与 infer_model（见下方）。
"""

import os
import sys
import json
import time
import argparse
import random
import shutil
import subprocess
import string
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


# ---------- 全局配置 ----------

CONFIG = {}
RUNTIME_PROFILE = {}
SEED = int(os.environ.get("TSASR_SEED", "20260830"))


def _seed_everything(seed=SEED):
    """固定当前推理链使用的随机状态。"""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------- 用户实现接口（预留） ----------

def load_model(model_path, device):
    """加载模型。

    Args:
        model_path: 模型路径（文件或目录）。
        device:     推理设备字符串，如 "cpu" / "cuda:0"。
    Returns:
        模型对象（任意类型），传给 infer_model。
    model_path 必须指向完整 F210 模型根目录。
    """
    from tsasr_f210 import F210ModelPaths, F210TSASR

    model_root = Path(model_path).expanduser().resolve()
    if not model_root.is_dir():
        raise FileNotFoundError(f"模型根目录不存在: {model_root}")
    configured_threshold = float(CONFIG.get("presence_threshold", 0.59))
    if configured_threshold != 0.59:
        raise ValueError("F210 提交模型的 presence_threshold 固定为 0.59")
    profile_root = Path(RUNTIME_PROFILE.get("_path", __file__)).resolve().parent.parent
    def profile_path(name):
        value = RUNTIME_PROFILE.get(name)
        if not value:
            return None
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (profile_root / candidate).resolve()
    lstm_manifest = profile_path("lstm_manifest")
    redim_manifest = profile_path("redim_manifest")
    if lstm_manifest is not None:
        os.environ.setdefault("TSASR_LSTM_MANIFEST", str(lstm_manifest))
    if redim_manifest is not None:
        os.environ.setdefault("TSASR_REDIM_MANIFEST", str(redim_manifest))
    if "prefetch_presence" in RUNTIME_PROFILE:
        os.environ.setdefault("TSASR_PREFETCH_PRESENCE", "1" if RUNTIME_PROFILE["prefetch_presence"] else "0")
    if "reuse_dae_cue" in RUNTIME_PROFILE:
        os.environ.setdefault("TSASR_REUSE_DAE_CUE", "1" if RUNTIME_PROFILE["reuse_dae_cue"] else "0")
    _seed_everything()
    return F210TSASR(
        F210ModelPaths.from_root(model_root),
        device=device,
        threshold=0.59,
        verify_sha256=bool(CONFIG.get("verify_external_sha256", False)),
        manifest_path=Path(__file__).resolve().parent / "config/model_manifest.json",
        lstm_manifest=lstm_manifest,
        redim_manifest=redim_manifest,
        dae_load_mode=RUNTIME_PROFILE.get("dae_load_mode"),
        nano_num_beams=int(RUNTIME_PROFILE.get("nano_num_beams", os.environ.get("TSASR_NANO_NUM_BEAMS", 4))),
        presence_parallel=RUNTIME_PROFILE.get("presence_parallel", os.environ.get("TSASR_PRESENCE_PARALLEL", "serial")),
        reuse_dae_cue=RUNTIME_PROFILE.get("reuse_dae_cue"),
    )


def infer_model(model, device, sample):
    """对单条样本推理，返回识别文本。

    Args:
        model:  load_model 的返回值。
        device: 推理设备字符串。
        sample: test.json 中的一条样本（dict）。其中所有 *.wav 字段的值
                已由框架解析为绝对路径（相对路径基于 --data-root 拼接）。
    Returns:
        识别文本字符串，写入 result.json 的 "content" 字段。
    同时兼容官方中文字段和项目内部英文别名。
    """
    enrollment = sample.get("唤醒音频", sample.get("enrollment_audio"))
    recognition = sample.get(
        "识别音频", sample.get("mixed_audio", sample.get("recognition_audio"))
    )
    wake_text = sample.get("唤醒文本", sample.get("enrollment_text"))
    if not isinstance(enrollment, (str, os.PathLike)):
        raise ValueError("缺少唤醒音频")
    if not isinstance(recognition, (str, os.PathLike)):
        raise ValueError("缺少识别音频")
    if not isinstance(wake_text, str) or not "".join(wake_text.split()):
        raise ValueError("缺少非空唤醒文本")
    _seed_everything()
    result = model.infer(Path(enrollment), Path(recognition), wake_text)
    output = str(result["output"])
    return "NULL" if not output.strip() else output


# ---------- 框架逻辑 ----------

def log(msg):
    print(msg, flush=True)


def _rss_mb():
    """当前进程 RSS，单位 MB。优先用 psutil，缺失则回退到 /proc/self/status。"""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        try:
            with open("/proc/self/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024  # kB → MB
        except Exception:
            pass
        return None


def _gpu_mem_mb(device):
    """指定 CUDA/NPU device 上的已分配内存（MB）。"""
    import torch
    kind = str(device).split(":")[0]
    if kind not in {"cuda", "npu"}:
        return None
    return getattr(torch, kind).memory_allocated(torch.device(device)) / (1024 * 1024)


def _configure_threads():
    """Apply the board profile before any model work starts."""
    threads = int(os.environ.get("TSASR_THREADS", RUNTIME_PROFILE.get("threads", 0) or 0))
    interop = int(os.environ.get("TSASR_INTEROP_THREADS", RUNTIME_PROFILE.get("interop_threads", 1) or 1))
    if not threads and not interop:
        return
    import torch
    if threads > 0:
        torch.set_num_threads(threads)
    if interop > 0:
        try:
            torch.set_num_interop_threads(interop)
        except RuntimeError:
            # A library imported before this entry point may have initialized
            # the inter-op pool. The already-selected value remains valid.
            pass


def _proc_metrics():
    """Return cheap process metrics without requiring psutil."""
    result = {"rss_mb": _rss_mb()}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                result["swap_mb"] = int(line.split()[1]) / 1024
                break
    except Exception:
        result["swap_mb"] = None
    try:
        fields = Path("/proc/self/stat").read_text().split()
        result["minor_faults"] = int(fields[9])
        result["major_faults"] = int(fields[11])
    except Exception:
        result["minor_faults"] = result["major_faults"] = None
    return result


def _atomic_json_dump(value, target):
    """Write a report atomically so failed runs cannot leave stale results."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _available_ram_mb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except Exception:
        pass
    return None


def _npu_health():
    if shutil.which("npu-smi") is None:
        return {"available": False, "status": "npu-smi-missing"}
    try:
        completed = subprocess.run(
            ["npu-smi", "info", "-t", "health", "-i", "0", "-c", "0"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        output = (completed.stdout + completed.stderr).strip()
        status = "alarm" if "Health Status                  : Alarm" in output else (
            "healthy" if "Health Status                  : Healthy" in output else "unknown"
        )
        return {"available": completed.returncode == 0, "status": status,
                "returncode": completed.returncode, "output": output[-2000:]}
    except Exception as exc:
        return {"available": False, "status": "query-error", "error": str(exc)}


def _load_runtime_profile(path):
    global RUNTIME_PROFILE
    if not path:
        RUNTIME_PROFILE = {}
        return
    profile_path = Path(path).expanduser().resolve()
    RUNTIME_PROFILE = json.loads(profile_path.read_text(encoding="utf-8"))
    RUNTIME_PROFILE["_path"] = str(profile_path)
    log(f"[*] runtime profile: {profile_path}")


def _preflight(model_path, device, output_path, *, strict=False):
    """Check assets and resources before a potentially long model load."""
    root = Path(model_path).expanduser().resolve()
    report = {
        "status": "passed", "device": str(device), "model_root": str(root),
        "profile": RUNTIME_PROFILE.get("_path"),
        "available_ram_mb": _available_ram_mb(),
        "disk_free_mb": shutil.disk_usage(root).free / (1024 * 1024),
        "process": _proc_metrics(),
    }
    errors = []
    if not root.is_dir():
        errors.append(f"model root missing: {root}")
    manifest_path = Path(__file__).resolve().parent / "config/model_manifest.json"
    if root.is_dir() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, spec in manifest.get("assets", {}).items():
            asset = root / spec["relative_path"]
            if not asset.is_file():
                errors.append(f"missing asset {name}: {asset}")
    if str(device).startswith("npu"):
        manifest_defaults = {
            "TSASR_LSTM_MANIFEST": RUNTIME_PROFILE.get("lstm_manifest"),
            "TSASR_REDIM_MANIFEST": RUNTIME_PROFILE.get("redim_manifest"),
        }
        profile_root = Path(RUNTIME_PROFILE.get("_path", __file__)).resolve().parent.parent
        for env_name in ("TSASR_LSTM_MANIFEST", "TSASR_REDIM_MANIFEST"):
            manifest = os.environ.get(env_name) or manifest_defaults[env_name]
            if manifest and not Path(manifest).expanduser().is_absolute():
                manifest = str((profile_root / manifest).resolve())
            if manifest and not Path(manifest).expanduser().is_file():
                errors.append(f"missing {env_name}: {manifest}")
        report["npu_health"] = _npu_health()
        if strict and RUNTIME_PROFILE.get("require_healthy_npu", False):
            if report["npu_health"].get("status") != "healthy":
                errors.append("NPU health is not healthy")
    minimum_ram = float(RUNTIME_PROFILE.get("min_available_ram_mb", 0) or 0)
    if report["available_ram_mb"] is not None and report["available_ram_mb"] < minimum_ram:
        errors.append(f"available RAM below profile minimum: {report['available_ram_mb']:.1f} < {minimum_ram:.1f} MiB")
    minimum_disk = float(RUNTIME_PROFILE.get("min_free_disk_mb", 0) or 0)
    if report["disk_free_mb"] < minimum_disk:
        errors.append(f"free disk below profile minimum: {report['disk_free_mb']:.1f} < {minimum_disk:.1f} MiB")
    report["errors"] = errors
    if errors and strict:
        report["status"] = "failed"
    elif errors:
        report["status"] = "warning"
    return report


def _sync_device(device):
    """Synchronize accelerator work; errors must invalidate timing."""
    import torch
    kind = str(device).split(":")[0]
    if kind in {"cuda", "npu"}:
        getattr(torch, kind).synchronize(torch.device(device))


def _normalize_text(text):
    """与项目 CER_TSASR.py 一致的字符级归一化。"""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text)).lower().strip()
    return "".join(
        ch for ch in normalized
        if ch not in string.whitespace
        and not unicodedata.category(ch).startswith("P")
    )


def _edit_counts(reference, hypothesis):
    """返回字符编辑距离与参考字符数，不引入运行时在线依赖。"""
    ref = _normalize_text(reference)
    hyp = _normalize_text(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, ref_char in enumerate(ref, 1):
        current = [i]
        for j, hyp_char in enumerate(hyp, 1):
            current.append(min(
                previous[j - 1] + int(ref_char != hyp_char),
                previous[j] + 1,
                current[j - 1] + 1,
            ))
        previous = current
    return previous[-1], len(ref)


def _label_and_cer(sample, content):
    """返回官方 label/cer 字段以及用于 Present 微平均的计数。"""
    if "识别文本" in sample:
        raw_label = sample["识别文本"]
    elif "label" in sample:
        raw_label = sample["label"]
    else:
        return None, None, 0, 0

    label_is_null = raw_label is None or _normalize_text(raw_label) in {"", "null"}
    if label_is_null:
        prediction_is_null = _normalize_text(content) in {"", "null"}
        return "NULL", 0.0 if prediction_is_null else 1.0, 0, 0

    hypothesis = "" if _normalize_text(content) == "null" else content
    errors, reference_characters = _edit_counts(raw_label, hypothesis)
    sample_cer = errors / reference_characters if reference_characters else 0.0
    return str(raw_label), sample_cer, errors, reference_characters


def load_config(path):
    """加载 JSON 配置文件到全局 CONFIG。"""
    global CONFIG
    if not path:
        return
    with open(path, encoding="utf-8") as f:
        CONFIG = json.load(f)
    log(f"[*] 已加载配置: {path}（{len(CONFIG)} 个键）")


def load_test_json(path):
    """读取测试集描述文件。

    兼容两种格式：
      - JSONL：每行一个 JSON 对象
      - 顶层 JSON 数组
    """
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    samples = []
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            samples.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} 第 {i} 行解析失败: {e}")
    return samples


def resolve_audio_paths(sample, data_root):
    """把样本中所有 *.wav 字段的值解析为绝对路径。

    相对路径基于 data_root 拼接；绝对路径保持不变。
    返回样本的浅拷贝，不修改原始 dict。
    """
    out = dict(sample)
    for k, v in sample.items():
        if isinstance(v, str) and v.lower().endswith(".wav"):
            out[k] = v if os.path.isabs(v) else os.path.join(data_root, v)
    return out


def run(args):
    load_config(args.config)
    _load_runtime_profile(args.runtime_profile)
    if args.nano_num_beams is not None:
        RUNTIME_PROFILE["nano_num_beams"] = args.nano_num_beams
    if args.presence_parallel is not None:
        RUNTIME_PROFILE["presence_parallel"] = args.presence_parallel
    _configure_threads()
    preflight = _preflight(args.model_path, args.device, args.output,
                           strict=args.preflight_only)
    if args.preflight_only:
        _atomic_json_dump(preflight, args.output)
        for error in preflight.get("errors", []):
            log(f"[!] preflight: {error}")
        return 0 if preflight["status"] == "passed" else 2
    if preflight.get("errors"):
        for error in preflight["errors"]:
            log(f"[!] preflight warning: {error}")
    samples = load_test_json(args.test_json)
    log(f"[*] 读取 {len(samples)} 条样本: {args.test_json}")
    if not samples:
        log("[!] 无样本，退出")
        return

    log(f"[*] 加载模型: {args.model_path}（device={args.device}）")
    model = None
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    try:
        model = load_model(args.model_path, args.device)
        profile = args.profile
        cpu_mem = gpu_mem = None
        if profile:
            cpu_mem = _rss_mb()
            gpu_mem = _gpu_mem_mb(args.device)
            log(f"[*] profile: load_model 后 cpu_mem={cpu_mem} MB, gpu_mem={gpu_mem} MB")

        results = []
        sample_metrics = []
        total_infer = 0.0
        total_errors = 0
        total_reference_characters = 0
        for i, s in enumerate(samples, 1):
            s_abs = resolve_audio_paths(s, args.data_root)
            _sync_device(args.device)
            t0 = time.perf_counter()
            try:
                content = infer_model(model, args.device, s_abs)
            except Exception as e:
                log(f"[!] 样本 {s.get('id')} 推理失败: {e}")
                raise RuntimeError(f"样本 {s.get('id')} 推理失败") from e
            _sync_device(args.device)
            elapsed = time.perf_counter() - t0
            total_infer += elapsed
            label, sample_cer, errors, reference_characters = _label_and_cer(s, content)
            total_errors += errors
            total_reference_characters += reference_characters
            results.append({
                "id": s.get("id"),
                "content": content,
                "label": label,
                "cer": None if sample_cer is None else f"{sample_cer:.6f}",
            })
            if profile:
                sample_metrics.append({
                    "id": s.get("id"), "seconds": elapsed,
                    "gpu_mem_mb": _gpu_mem_mb(args.device),
                    "process": _proc_metrics(),
                })
            if i % 100 == 0 or i == len(samples):
                log(f"[*] 进度 {i}/{len(samples)}")

        final_cer = (
            total_errors / total_reference_characters
            if total_reference_characters else None
        )
        out_obj = {"status": "passed", "started_at": started_at,
                   "result": {
                       "results": results,
                       "final_cer": None if final_cer is None else f"{final_cer:.6f}",
                       "duration": f"{total_infer:.6f}",
                   },
                   "configuration": {
                       "nano_num_beams": getattr(model, "nano_num_beams", 4),
                       "presence_parallel": getattr(model, "presence_parallel", "serial"),
                   }}
        if profile:
            avg_dur = total_infer / len(results) if results else 0.0
            out_obj["result"].update({
                "avg_dur": round(avg_dur, 6),
                "cpu_mem": round(cpu_mem, 4) if cpu_mem is not None else None,
                "gpu_mem": round(gpu_mem, 4) if gpu_mem is not None else None,
            })
            out_obj["telemetry"] = {
                "preflight": preflight,
                "load_seconds": time.perf_counter() - started,
                "samples": sample_metrics,
                "process_after": _proc_metrics(),
            }
            log(f"[*] profile: 推理总耗时 {total_infer:.4f}s, avg_dur={avg_dur:.6f}s")
        _atomic_json_dump(out_obj, args.output)
        log(f"[*] 已写出: {args.output}（{len(results)} 条）")
        return 0
    except Exception as exc:
        failure = {
            "status": "failed", "started_at": started_at,
            "error": f"{type(exc).__name__}: {exc}",
            "telemetry": {"preflight": preflight, "elapsed_seconds": time.perf_counter() - started,
                           "process_after": _proc_metrics()},
        }
        _atomic_json_dump(failure, args.output)
        raise
    finally:
        if model is not None and hasattr(model, "close"):
            model.close()


def main():
    ap = argparse.ArgumentParser(description="基础测试框架")
    ap.add_argument("--config", default=None, help="配置文件路径（JSON，可选）")
    ap.add_argument("--data-root", required=True, help="数据集根目录")
    ap.add_argument("--test-json", required=True, help="测试集描述文件路径 (*.json)")
    ap.add_argument("--model-path", required=True, help="模型路径")
    ap.add_argument("--device", default="cpu", help="推理设备，如 cuda:0 / npu:0")
    ap.add_argument("-o", "--output", default="result.json", help="输出 result.json 路径")
    ap.add_argument("--profile", action="store_true", help="开启推理耗时/内存/显存统计，写入 result.json")
    ap.add_argument("--runtime-profile", default=None, help="板端运行 profile JSON")
    ap.add_argument("--nano-num-beams", type=int, choices=(1, 4), default=None,
                    help="Nano 解码 beam 数；默认从 runtime profile 读取")
    ap.add_argument("--presence-parallel", choices=("serial", "cpu_npu", "npu_streams", "auto"),
                    default=None, help="存在性模型调度模式")
    ap.add_argument("--preflight-only", action="store_true", help="只做资产和资源预检，不加载模型")
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
