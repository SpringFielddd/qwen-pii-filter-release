"""本地训练监控（替代 W&B）。

功能：
1. 指标记录：loss、lr、grad_norm、val_loss、span_f1 等，存 JSONL
2. 实时可视化：TensorBoard（本地启动，浏览器查看）
3. 训练产物管理：自动保存 checkpoint、日志、配置到统一目录
4. 超参数对比：多组实验的指标汇总对比（CSV + 图表）

用法:
    from src.monitor import ExperimentMonitor

    monitor = ExperimentMonitor(
        run_name="lr1e-3_bs4",
        output_dir="outputs/runs",
        config={"lr": 1e-3, "batch_size": 4},
    )

    # 训练循环中
    monitor.log(step=100, loss=0.5, lr=1e-3, grad_norm=1.2)
    monitor.log_eval(step=500, val_loss=0.4, span_f1=0.65)

    # 训练结束
    monitor.finish()
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.tensorboard import SummaryWriter


class ExperimentMonitor:
    """单次实验的监控器。

    负责：
    - 创建实验目录（config.yaml、metrics.jsonl、events、checkpoints、logs）
    - 记录训练指标（JSONL + TensorBoard）
    - 保存 checkpoint
    - 生成实验摘要
    """

    def __init__(
        self,
        run_name: str,
        output_dir: str = "outputs/runs",
        config: Optional[Dict] = None,
        resume: bool = False,
    ):
        """初始化监控器。

        Args:
            run_name: 实验名称（如 "lr1e-3_bs4"）
            output_dir: 输出根目录
            config: 实验配置（会保存到 config.yaml）
            resume: 是否恢复已有实验（继续写日志）
        """
        self.run_name = run_name
        self.run_dir = Path(output_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # 子目录
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.log_dir = self.run_dir / "logs"
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)

        # 保存配置
        if config is not None:
            import yaml
            config_path = self.run_dir / "config.yaml"
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.dump(config, f, allow_unicode=True, default_flow_style=False)

        # 指标文件
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.eval_metrics_path = self.run_dir / "eval_metrics.jsonl"

        # TensorBoard
        self.tb_writer = SummaryWriter(log_dir=str(self.run_dir / "events"))

        # 状态
        self.start_time = time.time()
        self.step = 0
        self.best_val_loss = float("inf")
        self.best_span_f1 = 0.0

        # 如果 resume，加载已有指标
        if resume and self.metrics_path.exists():
            self._load_existing_metrics()

    def _load_existing_metrics(self):
        """加载已有指标（用于恢复实验）。"""
        try:
            with open(self.metrics_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        record = json.loads(line)
                        self.step = max(self.step, record.get("step", 0))
        except Exception:
            pass

    def log(self, step: int, **metrics):
        """记录训练指标。

        Args:
            step: 当前步数
            **metrics: 指标字典，如 loss=0.5, lr=1e-3, grad_norm=1.2
        """
        record = {
            "step": step,
            "timestamp": time.time(),
            **metrics,
        }

        # 写 JSONL
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # 写 TensorBoard
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.tb_writer.add_scalar(f"train/{key}", value, step)

        self.step = step

    def log_eval(self, step: int, **metrics):
        """记录验证指标。

        Args:
            step: 当前步数
            **metrics: 指标字典，如 val_loss=0.4, span_f1=0.65
        """
        record = {
            "step": step,
            "timestamp": time.time(),
            **metrics,
        }

        # 写 JSONL
        with open(self.eval_metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # 写 TensorBoard
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.tb_writer.add_scalar(f"eval/{key}", value, step)

        # 更新最佳指标
        if "val_loss" in metrics:
            self.best_val_loss = min(self.best_val_loss, metrics["val_loss"])
        # span_f1 可能为 None（未启用 span F1 评估时），需要跳过
        if metrics.get("span_f1") is not None:
            self.best_span_f1 = max(self.best_span_f1, metrics["span_f1"])

    def save_checkpoint(self, model, tokenizer, name: str = "checkpoint",
                        save_backbone: bool = False):
        """保存 checkpoint。

        Args:
            model: 模型
            tokenizer: tokenizer
            name: checkpoint 名称（如 "checkpoint-1000"）
            save_backbone: 是否保存 backbone 权重。
                冻结 backbone 时无需保存（只存分类头，约 20MB）；
                全量微调/部分微调时必须为 True，否则训练后的 backbone 更新会丢失，
                重新加载时用的是原始 backbone + 新分类头，评估结果会严重失真。
        """
        ckpt_dir = self.checkpoint_dir / name
        ckpt_dir.mkdir(exist_ok=True)

        model.save_pretrained(ckpt_dir, save_backbone=save_backbone)
        tokenizer.save_pretrained(ckpt_dir)

    def log_text(self, text: str, filename: str = "train.log"):
        """记录文本日志。

        Args:
            text: 日志内容
            filename: 日志文件名
        """
        log_path = self.log_dir / filename
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def get_summary(self) -> Dict:
        """生成实验摘要。

        Returns:
            摘要字典
        """
        elapsed = time.time() - self.start_time
        return {
            "run_name": self.run_name,
            "run_dir": str(self.run_dir),
            "total_steps": self.step,
            "elapsed_seconds": elapsed,
            "best_val_loss": self.best_val_loss if self.best_val_loss != float("inf") else None,
            "best_span_f1": self.best_span_f1 if self.best_span_f1 > 0 else None,
        }

    def finish(self):
        """结束实验，保存摘要。"""
        summary = self.get_summary()
        summary_path = self.run_dir / "summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        self.tb_writer.close()
        return summary


class ExperimentComparator:
    """多组实验对比。

    负责：
    - 汇总多组实验的指标
    - 生成对比表（CSV）
    - 生成对比图（PNG）
    """

    def __init__(self, runs_dir: str = "outputs/runs"):
        self.runs_dir = Path(runs_dir)

    def load_all_runs(self) -> list:
        """加载所有实验的摘要。

        Returns:
            实验摘要列表
        """
        summaries = []
        for run_dir in sorted(self.runs_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            summary_path = run_dir / "summary.json"
            if summary_path.exists():
                with open(summary_path, "r", encoding="utf-8") as f:
                    summaries.append(json.load(f))
        return summaries

    def load_metrics(self, run_name: str) -> list:
        """加载单次实验的指标。

        Args:
            run_name: 实验名称

        Returns:
            指标记录列表
        """
        metrics_path = self.runs_dir / run_name / "metrics.jsonl"
        if not metrics_path.exists():
            return []

        records = []
        with open(metrics_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def load_eval_metrics(self, run_name: str) -> list:
        """加载单次实验的验证指标。

        Args:
            run_name: 实验名称

        Returns:
            验证指标记录列表
        """
        eval_path = self.runs_dir / run_name / "eval_metrics.jsonl"
        if not eval_path.exists():
            return []

        records = []
        with open(eval_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records

    def generate_summary_csv(self, output_path: str = "outputs/compare/summary.csv"):
        """生成汇总表。

        Args:
            output_path: 输出路径
        """
        import csv

        summaries = self.load_all_runs()
        if not summaries:
            print("没有实验数据")
            return

        # 创建输出目录
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # 写 CSV
        fieldnames = ["run_name", "total_steps", "elapsed_seconds", "best_val_loss", "best_span_f1"]
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in summaries:
                writer.writerow({
                    "run_name": s.get("run_name", ""),
                    "total_steps": s.get("total_steps", 0),
                    "elapsed_seconds": s.get("elapsed_seconds", 0),
                    "best_val_loss": s.get("best_val_loss", ""),
                    "best_span_f1": s.get("best_span_f1", ""),
                })

        print(f"汇总表已保存到: {output_path}")

    def generate_comparison_plot(self, metric: str = "loss", output_path: str = "outputs/compare/comparison.png"):
        """生成对比图。

        Args:
            metric: 指标名称（如 "loss"、"val_loss"、"span_f1"）
            output_path: 输出路径
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib 未安装，无法生成图表")
            return

        summaries = self.load_all_runs()
        if not summaries:
            print("没有实验数据")
            return

        # 创建输出目录
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # 画图
        plt.figure(figsize=(10, 6))

        for s in summaries:
            run_name = s.get("run_name", "")
            # 加载训练指标
            records = self.load_metrics(run_name)
            if not records:
                continue

            steps = [r.get("step", 0) for r in records]
            values = [r.get(metric, None) for r in records]
            # 过滤 None
            valid = [(s, v) for s, v in zip(steps, values) if v is not None]
            if valid:
                steps, values = zip(*valid)
                plt.plot(steps, values, label=run_name, alpha=0.7)

        plt.xlabel("Step")
        plt.ylabel(metric)
        plt.title(f"Training {metric} Comparison")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()

        print(f"对比图已保存到: {output_path}")


def get_monitor(run_name: str, output_dir: str = "outputs/runs", config: Optional[Dict] = None, resume: bool = False) -> ExperimentMonitor:
    """获取监控器实例（工厂函数）。

    Args:
        run_name: 实验名称
        output_dir: 输出根目录
        config: 实验配置
        resume: 是否恢复已有实验

    Returns:
        ExperimentMonitor 实例
    """
    return ExperimentMonitor(run_name, output_dir, config, resume)