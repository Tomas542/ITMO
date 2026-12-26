"""Evaluate saved lab 6 and coursework checkpoints on one protocol.

Each checkpoint gets VoxCeleb1-O cleaned EER with two scorers, closed-set
accuracy on the full iden_split label-2 list, and parameter and MAC counts.
"""

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
LAB6 = ROOT / "lab6"
for path in (str(ROOT), str(LAB6)):
    if path not in sys.path:
        sys.path.insert(0, path)

from common import get_eer
from common.scoring import compute_scores as compute_lab_scores
from coursework.dataset import (
    TRAIN_MAP,
    VAL_MAP,
    MapDataset,
    load_o_files,
    load_split,
    speaker_index,
    test_speaker_ids,
)
from coursework.eval import (
    PROTOCOL_PATH,
    SHARED_WAV,
    VerificationDataset,
    extract_embeddings,
    score_protocol,
)
from coursework.model import build_model
from coursework.train import accuracy
from exercises_blank import (
    MaxoutSegmentLevel,
    SSLDownstream,
    StatPoolLayer,
    TDNNSimple,
    MainModel as Lab6MainModel,
    WhisperEncoder,
    tar_imp_hists,
)
from LossFunction import AAMSoftmaxLoss
from whisper_fbanks import ExtractWhisperFbanks80

DATA = ROOT / "data"
# The coursework val map holds 6670 of the 14642 iden_split label-2 files. The rest are here.
REST_OF_VAL_MAP = DATA / "lists" / "voxceleb1_test_to_mnt.txt"
DEFAULT_CHECKPOINTS = [
    DATA / "lab6_models" / "lab6_model_0034.pth",
    DATA / "lab6_models" / "lab6_model_0039.pth",
    DATA / "coursework_models" / "coursework_model_0034.pth",
]


def checkpoint_kind(checkpoint):
    state = checkpoint["model"]
    if "variant" in checkpoint:
        return checkpoint["variant"]
    # Checkpoints saved before variants were named are recognised by their layout.
    if any(key.startswith("__S__.") for key in state):
        return "lab6_baseline"
    if any(key.startswith("speaker.pool_branch.") for key in state):
        return "time_pool"
    raise ValueError("unknown checkpoint layout")


def build_lab6_baseline(n_classes):
    speaker = SSLDownstream(
        preproc=ExtractWhisperFbanks80(pad_data=False),
        feat_extractor=WhisperEncoder.build_model(model_name="tiny", load_weight=True, n_layer=-1),
        frame_level_block=TDNNSimple(n_layers=1, in_ch=384, out_ch=1024),
        pooling_block=StatPoolLayer.by_string_mode(mode="MV"),
        segment_level_block=MaxoutSegmentLevel(input_dim=2048, output_dim=512, enable_batch_norm=True),
        freeze_feats=False,
    )
    loss = AAMSoftmaxLoss(nOut=512, nClasses=n_classes, margin=0.35, scale=32.0)
    return Lab6MainModel(speaker, loss)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    kind = checkpoint_kind(checkpoint)
    head = "__L__.weight" if kind == "lab6_baseline" else "loss.weight"
    n_classes = state[head].shape[0]
    model = build_lab6_baseline(n_classes) if kind == "lab6_baseline" else build_model(n_classes, variant=kind)
    model.load_state_dict(state)
    return model, kind, checkpoint.get("num_epoch", checkpoint.get("epoch"))


def display_path(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def embedder(model, kind):
    return model.__S__ if kind == "lab6_baseline" else model.speaker


def count_macs(module, waveform):
    # MACs per input row: conv and linear layers, plus the QK^T and attention-weighted
    # sum products. Two rows are run so that the batch axis can be told apart from the
    # time axis in the attention tensors. Whisper has its own MultiHeadAttention class,
    # so attention layers are matched on the class name.
    total = 0
    batch = 2

    def count_layer(layer, inputs, output):
        nonlocal total
        total += output.numel() * layer.weight[0].numel()

    def count_attention(layer, inputs, output):
        nonlocal total
        tensors = output[0] if isinstance(output, tuple) else output
        shape = tensors.shape
        frames = shape[1] if shape[0] == batch else shape[0]
        total += 2 * batch * frames * frames * shape[-1]

    handles = [
        layer.register_forward_hook(count_layer)
        for layer in module.modules()
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear))
    ]
    handles += [
        layer.register_forward_hook(count_attention)
        for layer in module.modules()
        if type(layer).__name__.lower() == "multiheadattention"
    ]
    rows = waveform.repeat((batch,) + (1,) * (waveform.dim() - 1))
    with torch.no_grad():
        module(rows)
    for handle in handles:
        handle.remove()
    return total // batch


def model_size(model, kind):
    part = embedder(model, kind)
    size = {"params": sum(parameter.numel() for parameter in part.parameters())}
    for seconds, frames in ((2, 200), (4, 400)):
        samples = frames * 160 + 240  # same tail as common.loadWAV
        size[f"macs_{seconds}s"] = count_macs(part, torch.zeros(1, samples))
    return size


def with_progress(loader, total, label, every):
    start = time.time()
    for index, batch in enumerate(loader, 1):
        if index % every == 0 or index == total:
            print(f"  {label}: {index}/{total} ({index / (time.time() - start):.0f} it/s)", flush=True)
        yield batch


def take_every(items, limit):
    # A strided subset keeps a mix of speakers, unlike the first N sorted files.
    step = max(1, len(items) // limit)
    return items[::step]


def build_test(args):
    protocol_lines = [line for line in PROTOCOL_PATH.read_text().splitlines() if line.strip()]
    protocol_path = PROTOCOL_PATH
    if args.limit:
        # A strided subset of trials keeps a mix of target and impostor pairs.
        protocol_lines = protocol_lines[:: max(1, len(protocol_lines) // args.limit)]
        protocol_path = args.out / "_limited_protocol.txt"
        protocol_path.write_text("\n".join(protocol_lines) + "\n")
        files = sorted({name for line in protocol_lines for name in line.split()[-2:]})
    else:
        files, _mapped = load_o_files()
    dataset = VerificationDataset(files, SHARED_WAV, eval_frames=args.max_frames, num_eval=args.num_eval)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers)
    return loader, protocol_lines, protocol_path, len(files)


def build_validation(args):
    banned = test_speaker_ids()
    train_items = load_split(TRAIN_MAP, banned)
    val_items = load_split(VAL_MAP, banned) + load_split(REST_OF_VAL_MAP, banned)
    labels = speaker_index(train_items + val_items)  # same mapping as build_train_val
    if args.limit:
        val_items = take_every(val_items, args.limit)
    dataset = MapDataset(val_items, args.max_frames, labels, augment=False, evalmode=True)
    loader = DataLoader(dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.val_workers)
    return loader, len(val_items)


def evaluate(path, test, protocol_lines, protocol_path, validation, args):
    started = time.time()
    model, kind, epoch = load_checkpoint(path)
    model.eval()
    size = model_size(model, kind)
    model.cuda()
    model.eval()

    feats = extract_embeddings(model, with_progress(test, len(test), "embeddings", args.progress_every))
    result = {"checkpoint": display_path(path), "kind": kind, "epoch": epoch}
    result.update(size)
    result["test_files"] = len(test)

    result["eer_cosine"] = score_protocol(feats, protocol_path)
    scores, labels, _ = compute_lab_scores(feats, protocol_lines)
    target, impostor = tar_imp_hists(scores, labels)
    result["eer_lab6_score"], _ = get_eer(np.asarray(target), np.asarray(impostor))
    result["trials"] = len(scores)
    print(
        f"  EER {result['eer_cosine']:.3f}% (cosine), {result['eer_lab6_score']:.3f}% (lab 6 score),"
        f" {result['trials']} trials",
        flush=True,
    )

    if validation is not None:
        progress = with_progress(validation, len(validation), "validation", args.progress_every)
        result["val_accuracy"] = accuracy(model, progress)
        print(f"  validation accuracy {result['val_accuracy']:.3f}%", flush=True)

    result["seconds"] = time.time() - started
    del model
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="*", type=Path, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--num-eval", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=128)
    parser.add_argument("--val-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="keep about N trials and validation files (smoke test)")
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--out", type=Path, default=DATA / "eval_results")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    print(f"eval {stamp}: {torch.cuda.get_device_name(0)}, torch {torch.__version__}", flush=True)
    print(f"max_frames={args.max_frames}, num_eval={args.num_eval}, limit={args.limit}", flush=True)

    test, protocol_lines, protocol_path, n_test = build_test(args)
    print(f"test: {n_test} files, {len(protocol_lines)} trials", flush=True)
    validation = None
    if not args.skip_val:
        validation, n_val = build_validation(args)
        print(f"validation: {n_val} files", flush=True)

    results = []
    for path in args.checkpoints:
        print(f"\n{display_path(path)}", flush=True)
        try:
            results.append(evaluate(path, test, protocol_lines, protocol_path, validation, args))
        except Exception:
            traceback.print_exc()
            results.append({"checkpoint": display_path(path), "error": traceback.format_exc().splitlines()[-1]})

    header = f"\n{'checkpoint':44s} {'params':>8s} {'GMACs 2s':>9s} {'GMACs 4s':>9s} {'EER cos':>8s} {'EER lab6':>9s} {'val acc':>8s}"
    print(header, flush=True)
    for result in results:
        if "error" in result:
            print(f"{result['checkpoint']:44s} FAILED: {result['error']}", flush=True)
            continue
        print(
            f"{result['checkpoint']:44s} {result['params'] / 1e6:7.2f}M {result['macs_2s'] / 1e9:9.3f}"
            f" {result['macs_4s'] / 1e9:9.3f} {result['eer_cosine']:7.3f}% {result['eer_lab6_score']:8.3f}%"
            f" {result.get('val_accuracy', float('nan')):7.3f}%",
            flush=True,
        )

    summary = {
        "stamp": stamp,
        "gpu": torch.cuda.get_device_name(0),
        "max_frames": args.max_frames,
        "num_eval": args.num_eval,
        "limit": args.limit,
        "test_files": n_test,
        "trials": len(protocol_lines),
        "results": results,
    }
    out_file = args.out / f"eval_{stamp}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {out_file}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        print("\n=== EVAL FINISHED ===", flush=True)
