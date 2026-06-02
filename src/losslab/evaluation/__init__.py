"""Evaluation module for losslab."""
from losslab.evaluation.metrics import perplexity, bits_per_byte, token_accuracy
from losslab.evaluation.evaluator import Evaluator
from losslab.evaluation.throughput import ThroughputReport, benchmark_training_throughput
from losslab.evaluation.suite import QUICK_TASKS, STANDARD_TASKS, run_eval_suite

__all__ = [
    "perplexity", "bits_per_byte", "token_accuracy",
    "Evaluator", "ThroughputReport", "benchmark_training_throughput",
    "QUICK_TASKS", "STANDARD_TASKS", "run_eval_suite",
]
