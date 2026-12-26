"""Cosine scoring on the VoxCeleb1-O cleaned protocol."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import get_eer
from coursework.dataset import PROTOCOL_PATH, SHARED_WAV, VerificationDataset, load_o_files
from coursework.model import build_model


def extract_embeddings(model, loader):
    model.eval()
    feats = {}
    with torch.no_grad():
        for audio, names in loader:
            # audio: (B, num_eval, samples); names is a tuple of relative ids.
            embedding = model(audio)
            embedding = embedding.reshape(audio.shape[0], audio.shape[1], -1).cpu()
            for index, name in enumerate(names):
                feats[name] = embedding[index]
    return feats


def cosine_score(enroll, test):
    enroll = torch.nn.functional.normalize(enroll, dim=-1)
    test = torch.nn.functional.normalize(test, dim=-1)
    return torch.matmul(enroll, test.transpose(0, 1)).mean().item()


def score_protocol(feats, protocol_path=PROTOCOL_PATH):
    target = []
    impostor = []
    with open(protocol_path) as handle:
        for line in handle:
            label, enroll, test = line.split()
            score = cosine_score(feats[enroll], feats[test])
            if label == "1":
                target.append(score)
            else:
                impostor.append(score)
    eer, _threshold = get_eer(np.asarray(target), np.asarray(impostor))
    return eer


def evaluate_model(model, max_frames=400, num_eval=5, batch_size=1, num_workers=4):
    files, _mapped = load_o_files()
    dataset = VerificationDataset(files, SHARED_WAV, eval_frames=max_frames, num_eval=num_eval)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats = extract_embeddings(model, loader)
    model.train()
    return score_protocol(feats)


def evaluate_checkpoint(checkpoint_path, max_frames=400, num_eval=5, batch_size=1, num_workers=4):
    files, _mapped = load_o_files()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(
        checkpoint["n_classes"], variant=checkpoint.get("variant", "time_pool"), freeze_feats=False
    )
    model.load_state_dict(checkpoint["model"])
    model.cuda()
    model.eval()
    dataset = VerificationDataset(files, SHARED_WAV, eval_frames=max_frames, num_eval=num_eval)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    feats = extract_embeddings(model, loader)
    return score_protocol(feats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--num-eval", type=int, default=5)
    args = parser.parse_args()
    eer = evaluate_checkpoint(args.checkpoint, max_frames=args.max_frames, num_eval=args.num_eval)
    print(f"VoxCeleb1-O cleaned EER {eer:.3f}%")


if __name__ == "__main__":
    main()
