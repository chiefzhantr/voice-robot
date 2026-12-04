"""Method 2: DistilBERT with four classification heads (action, object, colour, location).

Train with train_bert.py (Colab GPU recommended, CPU also works in ~10 minutes).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from voicebot.goal import ACTION_LABELS, COLOR_LABELS, LOC_LABELS, OBJ_LABELS, Goal

HEADS = {"action": ACTION_LABELS, "obj_type": OBJ_LABELS, "color": COLOR_LABELS, "loc": LOC_LABELS}
BASE_MODEL = "distilbert-base-uncased"


class MultiHeadClassifier(nn.Module):
    def __init__(self, base: str = BASE_MODEL):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(base)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({k: nn.Linear(hidden, len(v)) for k, v in HEADS.items()})

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0])  # [CLS] token
        return {k: head(cls) for k, head in self.heads.items()}


def label_ids(row: dict) -> dict:
    """Map a dataset row to label indices; None -> 'none'/'unknown'."""
    ids = {}
    for k, labels in HEADS.items():
        v = row.get(k)
        if v is None:
            v = "unknown" if k == "action" else "none"
        ids[k] = labels.index(v)
    return ids


class BertParser:
    name = "bert"

    def __init__(self, model_dir: str | Path = "models/distilbert", device: str | None = None):
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        if not (model_dir / "heads.pt").exists():
            raise FileNotFoundError(f"No trained model in {model_dir}. Run: python train_bert.py")
        cfg = json.loads((model_dir / "config.json").read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
        self.model = MultiHeadClassifier(str(model_dir / "encoder"))
        self.model.heads.load_state_dict(torch.load(model_dir / "heads.pt", map_location="cpu"))
        self.model.to(self.device).eval()
        self.max_len = cfg.get("max_len", 32)

    @torch.no_grad()
    def parse_batch(self, texts: list[str]) -> list[Goal]:
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_len,
                             return_tensors="pt").to(self.device)
        logits = self.model(enc["input_ids"], enc["attention_mask"])
        preds = {k: v.argmax(-1).tolist() for k, v in logits.items()}
        goals = []
        for i in range(len(texts)):
            goals.append(Goal.from_dict({k: HEADS[k][preds[k][i]] for k in HEADS}))
        return goals

    def parse(self, text: str) -> Goal:
        return self.parse_batch([text])[0]
