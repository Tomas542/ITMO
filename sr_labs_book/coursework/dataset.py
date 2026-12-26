"""VoxCeleb1 loaders for the coursework trainer.

Train and validation utterances come from the local-to-shared maps.
The 40 VoxCeleb1 test speakers are excluded from both lists and are
used only by the verification protocol.
"""

import csv
import os
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import AugmentWAV, loadWAV

DATA = ROOT / "data"
META_PATH = DATA / "voxceleb1_test" / "vox1_meta.csv"
PROTOCOL_PATH = DATA / "voxceleb1_test" / "veri_test2.txt"
TRAIN_MAP = DATA / "lists" / "voxceleb1_train_to_mnt.txt"
VAL_MAP = DATA / "lists" / "voxceleb1_val_to_mnt.txt"
O_MAP = DATA / "lists" / "voxceleb1_o_to_mnt.txt"
MUSAN_PATH = DATA / "musan_split"
RIR_PATH = Path("./RIRS_NOISES/simulated_rirs")
SHARED_WAV = Path("./VoxCeleb1Identification/wav")


def test_speaker_ids(meta_path=META_PATH):
    speakers = set()
    with open(meta_path, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row["Set"].strip() == "test":
                speakers.add(row["VoxCeleb1 ID"].strip())
    if len(speakers) != 40:
        raise RuntimeError(f"expected 40 test speakers in {meta_path}, found {len(speakers)}")
    return speakers


def read_map(map_path):
    rows = []
    with open(map_path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            local_path, remote_path = line.split("\t")
            rows.append((local_path, remote_path))
    return rows


def utterance_id(path):
    # Shared and local wav paths both end with speaker/video/file.wav.
    parts = Path(path).parts
    return "/".join(parts[-3:])


def speaker_id(path):
    return Path(path).parts[-3]


def load_split(map_path, banned_speakers):
    items = []
    for _local_path, remote_path in read_map(map_path):
        spk = speaker_id(remote_path)
        if spk in banned_speakers:
            continue
        items.append((spk, remote_path))
    if not items:
        raise RuntimeError(f"no utterances left in {map_path}")
    return items


def speaker_index(items):
    speakers = sorted({spk for spk, _path in items})
    return {spk: idx for idx, spk in enumerate(speakers)}


class MapDataset(Dataset):
    def __init__(self, items, max_frames, labels, augment=False, musan_path=None, rir_path=None, evalmode=False):
        self.items = items
        self.max_frames = max_frames
        self.labels = labels
        self.augment = augment
        self.evalmode = evalmode
        self.augment_wav = None
        if augment:
            self.augment_wav = AugmentWAV(musan_path=str(musan_path), rir_path=str(rir_path), max_frames=max_frames)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        spk, path = self.items[index]
        audio = loadWAV(path, self.max_frames, evalmode=self.evalmode, num_eval=1)
        if self.augment:
            augtype = random.randint(0, 4)
            if augtype == 1:
                audio = self.augment_wav.reverberate(audio)
            elif augtype == 2:
                audio = self.augment_wav.additive_noise("music", audio)
            elif augtype == 3:
                audio = self.augment_wav.additive_noise("speech", audio)
            elif augtype == 4:
                audio = self.augment_wav.additive_noise("noise", audio)
        return torch.FloatTensor(audio), self.labels[spk]


class VerificationDataset(Dataset):
    def __init__(self, files, wav_root, eval_frames, num_eval):
        self.files = files
        self.wav_root = Path(wav_root)
        self.eval_frames = eval_frames
        self.num_eval = num_eval

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        rel = self.files[index]
        audio = loadWAV(str(self.wav_root / rel), self.eval_frames, evalmode=True, num_eval=self.num_eval)
        return torch.FloatTensor(audio), rel


def load_o_files(map_path=O_MAP, protocol_path=PROTOCOL_PATH):
    mapped = {}
    for _local_path, remote_path in read_map(map_path):
        mapped[utterance_id(remote_path)] = remote_path
    needed = set()
    with open(protocol_path) as handle:
        for line in handle:
            _label, enroll, test = line.split()
            needed.add(enroll)
            needed.add(test)
    missing = sorted(needed - set(mapped))
    if missing:
        raise RuntimeError(f"{len(missing)} O-protocol files are absent from {map_path}: {missing[:3]}")
    for rel in needed:
        if not os.path.isfile(mapped[rel]):
            raise FileNotFoundError(mapped[rel])
    return sorted(needed), mapped


def build_train_val(max_frames_train, max_frames_val, augment=True):
    banned = test_speaker_ids()
    train_items = load_split(TRAIN_MAP, banned)
    val_items = load_split(VAL_MAP, banned)
    labels = speaker_index(train_items + val_items)
    train_set = MapDataset(
        train_items,
        max_frames_train,
        labels,
        augment=augment,
        musan_path=MUSAN_PATH,
        rir_path=RIR_PATH,
    )
    val_set = MapDataset(val_items, max_frames_val, labels, augment=False, evalmode=True)
    return train_set, val_set, len(labels)
