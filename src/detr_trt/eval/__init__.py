"""Public evaluation helpers."""

from detr_trt.eval.coco_map import (
    CocoEvalResult,
    detections_to_coco_results,
    evaluate_dataset,
    locate_coco,
    resolve_category_ids,
    run_coco_eval,
)
from detr_trt.eval.onnx_runner import OnnxRunner
from detr_trt.eval.parity import ParityReport, compare_outputs

__all__ = [
    "CocoEvalResult",
    "OnnxRunner",
    "ParityReport",
    "compare_outputs",
    "detections_to_coco_results",
    "evaluate_dataset",
    "locate_coco",
    "resolve_category_ids",
    "run_coco_eval",
]
