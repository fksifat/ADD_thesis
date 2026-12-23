"""Frozen pretrained ChemBERTa features with chemistry-aware tokenization."""

import json, hashlib, re, time, urllib.request, argparse, os
import numpy as np
import pandas as pd
import torch
from .data import ROOT, SIZE

REV = "ed8a5374f2024ec8da53760af91a33fb8f6a15ff"
FILES = {
    "config.json": "b9ec477f76a173461741cb0f339b89661c9d9249af2f6a84df7593c3baede9b0",
    "tokenizer.json": "1197005224bc8917f46f8d6fc360aec71c6626858966e167b2ff8af62214f814",
    "pytorch_model.bin": "95571af26b61ba8d56b9d61ff108b5c9afe96fd69ea3cbd1901d9421e3d2dd6d",
}
TOKEN = re.compile(r"\[[^\]]+\]|Br|Cl|%\d\d|.")


def load_encoder(folder=None):
    from transformers import RobertaModel

    folder = folder or ROOT / "chemberta"
    folder.mkdir(exist_ok=True, parents=True)
    for file, checksum in FILES.items():
        f = folder / file
        if not f.exists():
            url = f"https://huggingface.co/DeepChem/ChemBERTa-77M-MLM/resolve/{REV}/{file}"
            urllib.request.urlretrieve(url, f)
        if hashlib.sha256(f.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Wrong ChemBERTa asset {file}")
    model = RobertaModel.from_pretrained(
        folder, local_files_only=True, add_pooling_layer=False
    )
    vocab = json.loads((folder / "tokenizer.json").read_text())["model"]["vocab"]
    return model.eval().requires_grad_(False), vocab


def tokens(s, vocab):
    # Avoid splitting Cl/Br and losing bracketed stereochemistry to empty BPE merges.
    return [vocab.get(x, vocab["[UNK]"]) for x in TOKEN.findall(s)]


@torch.inference_mode()
def encode(strings, encoder):
    model, vocab = encoder
    chunks = []
    for i, s in enumerate(strings):
        ids = tokens(s, vocab)
        for pos in range(0, max(1, len(ids)), 510):
            chunks.append(
                (i, [vocab["[CLS]"]] + ids[pos : pos + 510] + [vocab["[SEP]"]])
            )
    chunks.sort(key=lambda x: len(x[1]), reverse=True)
    output = torch.zeros(len(strings), 384)
    counts = torch.zeros(len(strings), 1)
    offset = 0
    while offset < len(chunks):
        width = len(chunks[offset][1])
        batch = chunks[offset : offset + min(128, 4096 // width)]
        offset += len(batch)
        ids = torch.full((len(batch), width), vocab["[PAD]"], dtype=torch.long)
        lengths = torch.tensor([len(r) for _, r in batch])
        for j, (_, r) in enumerate(batch):
            ids[j, : len(r)] = torch.tensor(r)
        mask = torch.arange(width) < lengths[:, None]
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state
        idx = torch.tensor([i for i, _ in batch])
        output.index_add_(0, idx, (h * mask[:, :, None]).sum(1))
        counts.index_add_(0, idx, lengths.float()[:, None])
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite language view")
    return (output / counts).numpy().astype(np.float16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Process missing blocks from the other end of the file",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = load_encoder()
    strings = pd.read_csv(ROOT / "molecules.csv", keep_default_na=False).smiles.tolist()
    folder = ROOT / "language"
    folder.mkdir(exist_ok=True)
    t = time.monotonic()
    offsets = range(0, len(strings), SIZE * 12)
    for i in reversed(offsets) if args.reverse else offsets:
        part = strings[i : i + SIZE * 12]
        path = folder / f"{i}.npy"
        if not path.exists():
            values = encode(part, encoder)
            tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(tmp, values)
            tmp.replace(path)
            print(
                i + len(part), len(strings), round(time.monotonic() - t, 1), flush=True
            )


if __name__ == "__main__":
    main()
