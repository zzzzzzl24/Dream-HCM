import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from ..utils import resolve

class HCMDataset(Dataset):
    def __init__(self, frame, cfg, table_preprocessor, stage, tokenizer=None,
                 max_length=512, max_chunks=2, training=False):
        self.frame = frame.reset_index(drop=True)
        self.stage = stage
        self.tables = table_preprocessor.transform(self.frame) if stage in {"table", "fusion"} else None
        self.has_text = self.frame.has_text.to_numpy()
        self.tokens = None
        if tokenizer is not None:
            # Findings are too long for one BERT window. Keep every token in up to
            # max_chunks windows, then aggregate the window embeddings in TextBranch.
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            content_length = max_length - tokenizer.num_special_tokens_to_add(pair=False)
            if content_length <= 0:
                raise ValueError("max_length must accommodate BERT special tokens")
            raw = tokenizer(self.frame["report"].tolist(), add_special_tokens=False,
                            truncation=False)["input_ids"]
            pad_id = tokenizer.pad_token_id
            if pad_id is None:
                raise ValueError("Text tokenizer must define a pad token")
            ids = torch.full((len(raw), max_chunks, max_length), pad_id, dtype=torch.long)
            masks = torch.zeros_like(ids)
            for row, token_ids in enumerate(raw):
                chunks = [token_ids[i:i + content_length]
                          for i in range(0, len(token_ids), content_length)] or [[]]
                if len(chunks) > max_chunks:
                    raise ValueError(f"Case {self.frame.iloc[row].case_id} needs "
                                     f"{len(chunks)} text chunks; increase --max-chunks")
                for chunk_index, chunk in enumerate(chunks):
                    sequence = tokenizer.build_inputs_with_special_tokens(chunk)
                    ids[row, chunk_index, :len(sequence)] = torch.tensor(sequence)
                    masks[row, chunk_index, :len(sequence)] = 1
            self.tokens = {"input_ids": ids, "attention_mask": masks}
        self.volume = None
        if stage in {"image", "fusion"}:
            from .image import VolumeDataset
            self.volume = VolumeDataset(self.frame, cfg, training=training)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        item = {"label": torch.tensor(float(row.label), dtype=torch.float32),
                "has_text": torch.tensor(bool(self.has_text[index])),
                "case_id": row.case_id, "center": row.center}
        if self.tables is not None:
            item["table"] = torch.from_numpy(self.tables[index])
        if self.tokens is not None:
            item["input_ids"] = self.tokens["input_ids"][index]
            item["attention_mask"] = self.tokens["attention_mask"][index]
        if self.volume is not None:
            item["image"] = self.volume[index][0]
        return item



def make_loader(frame, cfg, prep, stage, training=False):
    t = cfg["model"]["text"]
    tokenizer = AutoTokenizer.from_pretrained(resolve(t["pretrained"]), local_files_only=True) if stage in {"text", "fusion"} else None
    dataset = HCMDataset(frame, cfg, prep, stage, tokenizer, t["max_length"], t["max_chunks"], training)
    generator = torch.Generator().manual_seed(int(cfg["seed"]) + (int(training) if cfg["train"].get("seed_offsets", True) else 0))
    return DataLoader(dataset, batch_size=cfg["train"]["stages"][stage]["batch_size"],
                      shuffle=training, num_workers=cfg["train"]["workers"],
                      pin_memory=torch.cuda.is_available(),
                      generator=generator)
