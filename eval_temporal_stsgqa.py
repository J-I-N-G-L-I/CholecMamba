import argparse
import json
import math
import os
import re
import difflib
from collections import Counter
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, f1_score

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


TASK_TO_META = {
    "count": ("count", "count"),
    "duration": ("duration", "duration"),
    "motion": ("motion", "cat"),
    "ordering_text": ("ordering", "cat"),
    "ordering_bin": ("ordering", "bool"),
    "ordering_choice": ("ordering", "choice"),
    "extreme_text": ("extreme", "cat"),
    "extreme_reg": ("extreme", "seconds"),
    "extreme_bin": ("extreme", "bool"),
    "concurrency_bin": ("concurrency", "bool"),
    "concurrency_reg": ("concurrency", "seconds"),
    "concurrency_choice": ("concurrency", "choice"),
    "boundary_bin": ("boundary", "bool"),
    "boundary_reg": ("boundary", "seconds"),
    "boundary_text": ("boundary", "cat"),
    "phase_reg": ("phase_transition", "seconds"),
    "phase_text": ("phase_transition", "cat"),
    "phase_bin": ("phase_transition", "bool"),
    "phase_choice": ("phase_transition", "choice"),
}

CATEGORY_AGGREGATORS = {
    "boundary": {"bool": "bin", "cat": "cat", "seconds": "sec"},
    "concurrency": {"bool": "bin", "seconds": "sec", "choice": "cat"},
    "count": {"count": "count"},
    "duration": {"duration": "sec"},
    "extreme": {"bool": "bin", "cat": "cat", "seconds": "sec"},
    "motion": {"cat": "cat"},
    "ordering": {"bool": "bin", "cat": "cat", "choice": "cat"},
    "phase_transition": {"bool": "bin", "cat": "cat", "seconds": "sec", "choice": "cat"},
}


class BinAgg:
    def __init__(self):
        self.labels: List[int] = []
        self.preds: List[int] = []
        self.scores: List[float] = []

    def add(self, pred: int, label: int, prob: float = None):
        if pred is None or label is None:
            return
        self.labels.append(int(label))
        self.preds.append(int(pred))
        if prob is None:
            prob = float(pred)
        self.scores.append(float(prob))

    @property
    def n(self):
        return len(self.labels)

    def summary(self) -> Dict[str, Any]:
        if not self.labels:
            return {"n": 0, "type": "bool"}
        labels = np.array(self.labels)
        preds = np.array(self.preds)
        acc = float(np.mean(labels == preds))
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", zero_division=0
        )
        try:
            auroc = roc_auc_score(labels, self.scores)
        except ValueError:
            auroc = float("nan")
        return {
            "n": int(self.n),
            "type": "bool",
            "acc": acc,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "auroc": float(auroc),
        }

    def primary_score(self) -> float:
        if not self.labels:
            return 0.0
        return self.summary().get("f1", 0.0)


class CatAgg:
    def __init__(self, type_name: str = "cat"):
        self.labels: List[int] = []
        self.preds: List[int] = []
        self.topk: List[List[int]] = []
        self.type_name = type_name

    @property
    def n(self):
        return len(self.labels)

    def add(self, pred: int, label: int, topk: List[int] = None):
        if pred is None or label is None:
            return
        self.labels.append(int(label))
        self.preds.append(int(pred))
        if topk is None:
            topk = [int(pred)]
        self.topk.append([int(x) for x in topk])

    def summary(self) -> Dict[str, Any]:
        if not self.labels:
            return {"n": 0, "type": self.type_name}
        labels = np.array(self.labels)
        preds = np.array(self.preds)
        top1_acc = float(np.mean(labels == preds))
        top3_hits = [1.0 if lbl in tk[:3] else 0.0 for lbl, tk in zip(labels, self.topk)]
        top3_acc = float(np.mean(top3_hits)) if top3_hits else 0.0
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        return {
            "n": int(self.n),
            "type": self.type_name,
            "top1_acc": top1_acc,
            "top3_acc": top3_acc,
            "macro_f1": macro_f1,
        }

    def primary_score(self) -> float:
        if not self.labels:
            return 0.0
        return self.summary().get("top1_acc", 0.0)


class CountAgg:
    def __init__(self):
        self.labels: List[int] = []
        self.preds: List[int] = []
        self.topk: List[List[int]] = []

    @property
    def n(self):
        return len(self.labels)

    def add(self, pred: int, label: int, topk: List[int] = None):
        if pred is None or label is None:
            return
        self.labels.append(int(label))
        self.preds.append(int(pred))
        if topk is None:
            topk = [int(pred)]
        self.topk.append([int(x) for x in topk])

    def summary(self) -> Dict[str, Any]:
        if not self.labels:
            return {"n": 0, "type": "count"}
        labels = np.array(self.labels)
        preds = np.array(self.preds)
        top1_acc = float(np.mean(labels == preds))
        within1_acc = float(np.mean(np.abs(labels - preds) <= 1))
        macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        top3_hits = [1.0 if lbl in tk[:3] else 0.0 for lbl, tk in zip(labels, self.topk)]
        top3_acc = float(np.mean(top3_hits)) if top3_hits else 0.0
        return {
            "n": int(self.n),
            "type": "count",
            "top1_acc": top1_acc,
            "within1_acc": within1_acc,
            "macro_f1": macro_f1,
            "top3_acc": top3_acc,
        }

    def primary_score(self) -> float:
        if not self.labels:
            return 0.0
        return self.summary().get("top1_acc", 0.0)


class SecAgg:
    def __init__(self, type_name: str = "seconds"):
        self.labels: List[float] = []
        self.preds: List[float] = []
        self.type_name = type_name

    @property
    def n(self):
        return len(self.labels)

    def add(self, pred: float, label: float):
        if pred is None or label is None:
            return
        self.labels.append(float(label))
        self.preds.append(float(pred))

    def summary(self) -> Dict[str, Any]:
        if not self.labels:
            return {"n": 0, "type": self.type_name}
        labels = np.array(self.labels, dtype=float)
        preds = np.array(self.preds, dtype=float)
        mae = float(np.mean(np.abs(preds - labels)))
        rmse = float(np.sqrt(np.mean((preds - labels) ** 2)))
        denom = float(np.mean(np.abs(labels)))
        nmae_gt = float(mae / denom) if denom > 0 else float("inf")
        within_tau = {}
        for tau in [1.0, 2.0, 5.0]:
            within_tau[str(tau)] = float(np.mean(np.abs(preds - labels) <= tau))
        return {
            "n": int(self.n),
            "type": self.type_name,
            "mae": mae,
            "rmse": rmse,
            "nmae_gt": nmae_gt,
            "within_tau": within_tau,
        }

    def primary_score(self) -> float:
        if not self.labels:
            return 0.0
        nmae = self.summary().get("nmae_gt", float("inf"))
        if not math.isfinite(nmae):
            return 0.0
        return 1.0 / (1.0 + nmae)


def build_category_aggs() -> Dict[str, Dict[str, Any]]:
    aggs: Dict[str, Dict[str, Any]] = {}
    for category, type_map in CATEGORY_AGGREGATORS.items():
        aggs[category] = {}
        for answer_type, agg_type in type_map.items():
            if agg_type == "bin":
                aggs[category][answer_type] = BinAgg()
            elif agg_type == "cat":
                aggs[category][answer_type] = CatAgg(
                    type_name="choice" if answer_type == "choice" else "cat"
                )
            elif agg_type == "count":
                aggs[category][answer_type] = CountAgg()
            elif agg_type == "sec":
                aggs[category][answer_type] = SecAgg(
                    type_name="duration" if answer_type == "duration" else "seconds"
                )
    return aggs


def parse_bool(text: str) -> int:
    if text is None:
        return None
    text = text.lower()
    if any(tok in text for tok in ["yes", "true", "right", "correct", "present", "1"]):
        return 1
    if any(tok in text for tok in ["no", "false", "wrong", "absent", "0"]):
        return 0
    return None


def extract_first_number(text: str) -> float:
    if text is None:
        return None
    match = re.search(r"[-+]?[0-9]*\.?[0-9]+", text)
    return float(match.group()) if match else None


def match_choice(text: str, choices: List[str]) -> int:
    if text is None:
        return None
    if isinstance(choices, list) and choices:
        # numeric hint
        num = extract_first_number(text)
        if num is not None:
            if 0 <= int(num) < len(choices):
                return int(num)
            if 1 <= int(num) <= len(choices):
                return int(num) - 1
        text_low = text.lower()
        matches = [i for i, opt in enumerate(choices) if opt.lower() in text_low]
        if matches:
            return matches[0]
        best = difflib.get_close_matches(text_low, [c.lower() for c in choices], n=1, cutoff=0.0)
        if best:
            return [c.lower() for c in choices].index(best[0])
    # fallback to zero
    return 0 if choices else None


def normalize_frames(frame_info: Any) -> List[int]:
    if frame_info is None:
        return []
    if isinstance(frame_info, list):
        return [int(f) for f in frame_info]
    if isinstance(frame_info, dict):
        start = frame_info.get("start") or frame_info.get("start_frame")
        end = frame_info.get("end") or frame_info.get("end_frame")
        if start is not None and end is not None:
            start = int(start)
            end = int(end)
            if start == end:
                return [start]
            mid = start + max((end - start) // 2, 1)
            return [start, mid, end]
    if isinstance(frame_info, str) and "-" in frame_info:
        try:
            start, end = frame_info.split("-")
            return normalize_frames({"start": int(start), "end": int(end)})
        except ValueError:
            pass
    try:
        return [int(frame_info)]
    except (TypeError, ValueError):
        return []


def ensure_frame_paths(video_id: str, frame_ids: List[int], image_root: str, frame_format: str) -> List[str]:
    paths = []
    for fid in frame_ids:
        fname = frame_format.format(fid)
        path = os.path.join(image_root, video_id, fname)
        paths.append(path)
    return paths


class TemporalQADataset(Dataset):
    def __init__(
        self,
        qa_root: str,
        image_root: str,
        temporal_videos: List[str],
        tokenizer,
        image_processor,
        model_config,
        conv_mode: str,
        frame_format: str = "{:06d}.png",
    ):
        super().__init__()
        self.qa_root = qa_root
        self.image_root = image_root
        self.temporal_videos = temporal_videos
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_mode = conv_mode
        self.frame_format = frame_format

        self.samples = self._load_samples()

    def _load_samples(self) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        for vid in self.temporal_videos:
            json_path = os.path.join(self.qa_root, vid, "temporal_qa.json")
            if not os.path.isfile(json_path):
                raise FileNotFoundError(f"Missing QA file: {json_path}")
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                entries = data.get("qa_pairs") or data.get("data") or data.get("items") or []
                if not entries and "qas" in data:
                    entries = data["qas"]
            elif isinstance(data, list):
                entries = data
            else:
                entries = []
            for idx, qa in enumerate(entries):
                category, ans_type = self._resolve_task_meta(qa)
                question = qa.get("question") or qa.get("query") or qa.get("text") or ""
                answer = qa.get("answer") or qa.get("gt_answer") or qa.get("label")
                choices = qa.get("choices") or qa.get("options") or qa.get("candidates") or []
                frame_ids = normalize_frames(
                    qa.get("frames")
                    or qa.get("frame_ids")
                    or qa.get("temporal_window")
                    or qa.get("timestamps")
                    or qa.get("frame")
                    or qa.get("time")
                    or qa.get("time_span")
                )
                if not frame_ids:
                    start = qa.get("start_frame") or qa.get("start")
                    end = qa.get("end_frame") or qa.get("end")
                    if start is not None and end is not None:
                        frame_ids = normalize_frames({"start": start, "end": end})
                meta = {
                    "video_id": vid,
                    "question_id": f"{vid}_{idx}",
                    "question": question,
                    "category": category,
                    "task": qa.get("task") or qa.get("head") or qa.get("type") or category,
                    "answer_type": ans_type,
                    "answer": answer,
                    "choices": choices,
                    "frame_ids": frame_ids,
                }
                samples.append(meta)
        return samples

    def _resolve_task_meta(self, qa: Dict[str, Any]) -> Tuple[str, str]:
        task = qa.get("task") or qa.get("head") or qa.get("type")
        if task in TASK_TO_META:
            return TASK_TO_META[task]
        category = qa.get("category") or qa.get("qa_type") or qa.get("type") or "unknown"
        default_type = qa.get("answer_type") or "cat"
        return category, default_type

    def __len__(self):
        return len(self.samples)

    def _build_prompt(self, question: str, num_images: int) -> str:
        image_token = DEFAULT_IMAGE_TOKEN
        if getattr(self.model_config, "mm_use_im_start_end", False):
            image_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        prefix = (image_token + "\n") * max(1, num_images)
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], prefix + question)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    def __getitem__(self, idx):
        sample = self.samples[idx]
        frame_ids = sample.get("frame_ids") or [0]
        frame_paths = ensure_frame_paths(sample["video_id"], frame_ids, self.image_root, self.frame_format)
        images: List[Image.Image] = []
        image_sizes: List[Tuple[int, int]] = []
        for path in frame_paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing frame image: {path}")
            img = Image.open(path).convert("RGB")
            images.append(img)
            image_sizes.append(img.size)
        image_tensor = process_images(images, self.image_processor, self.model_config)
        prompt = self._build_prompt(sample["question"], len(images))
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        return {
            "input_ids": input_ids,
            "images": image_tensor,
            "image_sizes": image_sizes,
            "meta": sample,
        }


class SingleItemCollator:
    def __call__(self, batch):
        assert len(batch) == 1, "This evaluator currently supports batch_size=1"
        return batch[0]


def prepare_prediction(text: str, answer_type: str, choices: List[str]):
    if answer_type == "bool":
        pred = parse_bool(text)
        return pred, float(pred) if pred is not None else None
    if answer_type in ("cat", "choice"):
        pred = match_choice(text, choices)
        return pred, None
    if answer_type == "count":
        pred = extract_first_number(text)
        return int(pred) if pred is not None else None, None
    if answer_type in ("seconds", "duration"):
        pred = extract_first_number(text)
        return pred, None
    return None, None


def summarize_results(category_aggs: Dict[str, Dict[str, Any]]):
    by_category = {}
    macro_scores = []
    for category, type_map in category_aggs.items():
        cat_summary = {}
        for ans_type, agg in type_map.items():
            if agg.n == 0:
                continue
            res = agg.summary()
            cat_summary[ans_type] = res
            macro_scores.append(agg.primary_score())
        if cat_summary:
            by_category[category] = cat_summary
    overall = float(np.mean(macro_scores)) if macro_scores else 0.0
    return by_category, overall


def evaluate(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.checkpoint)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, args.model_base, model_name, device=args.device
    )
    tokenizer.padding_side = "right"
    model.eval()

    dataset = TemporalQADataset(
        qa_root=args.stsg_qa_root,
        image_root=args.image_root,
        temporal_videos=args.temporal_videos,
        tokenizer=tokenizer,
        image_processor=image_processor,
        model_config=model.config,
        conv_mode=args.conv_mode,
        frame_format=args.frame_format,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=SingleItemCollator(),
    )

    category_aggs = build_category_aggs()
    task_hist = Counter()

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

    for sample in tqdm(dataloader, desc="Evaluating"):
        input_ids = sample["input_ids"].unsqueeze(0).to(device)
        image_tensor = sample["images"]
        if isinstance(image_tensor, torch.Tensor):
            if image_tensor.dim() == 4:
                image_tensor = image_tensor.unsqueeze(0)
            elif image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(device=device, dtype=torch.float16)
        meta = sample["meta"]

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor,
                image_sizes=sample.get("image_sizes"),
                do_sample=args.temperature > 0,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
            )
        output_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

        task = meta.get("task") or meta.get("category")
        category, answer_type = TASK_TO_META.get(task, (meta.get("category"), meta.get("answer_type")))
        pred, prob = prepare_prediction(output_text, answer_type, meta.get("choices", []))
        gt = meta.get("answer")
        if gt is None:
            continue
        if answer_type == "bool":
            gt = parse_bool(str(gt))
        elif answer_type in ("cat", "choice", "count"):
            try:
                gt = int(gt)
            except (TypeError, ValueError):
                gt = match_choice(str(gt), meta.get("choices", []))
        else:
            gt = float(gt)

        if category not in category_aggs or answer_type not in category_aggs[category]:
            continue

        agg = category_aggs[category][answer_type]
        if isinstance(agg, BinAgg):
            agg.add(pred, gt, prob)
        elif isinstance(agg, CatAgg):
            agg.add(pred, gt)
        elif isinstance(agg, CountAgg):
            agg.add(pred, gt)
        elif isinstance(agg, SecAgg):
            agg.add(pred, gt)

        task_hist[task] += 1

    by_category, overall = summarize_results(category_aggs)
    result = {
        "task_hist": dict(task_hist),
        "by_category": by_category,
        "overall_macro_score": overall,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "cholecmamba_temporal_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Saved evaluation to {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CholecMamba on STSG temporal QA dataset")
    parser.add_argument(
        "--stsg_qa_root",
        type=str,
        default="/mnt/scratch/sc232jl/datasets/SSGVQA/data/STSG_QA_Pro_8_Classes",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default="/mnt/scratch/sc232jl/datasets/CholecT45/data",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the CholecMamba checkpoint",
    )
    parser.add_argument("--model_base", type=str, default=None, help="Optional base model path for LoRA checkpoints")
    parser.add_argument(
        "--temporal_videos",
        nargs="+",
        default=["VID22", "VID74", "VID60", "VID02", "VID43"],
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--conv_mode", type=str, default="llava_v1")
    parser.add_argument("--frame_format", type=str, default="{:06d}.png")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
