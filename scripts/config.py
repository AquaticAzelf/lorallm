"""Pinned constants for the companion dataset build."""


class _Counts(dict):
    """Counts with a computed ``train_total`` that is not a stored key.

    The plan requires ``COUNTS["train_total"]`` to be readable while the key
    itself stays out of iteration, so ``sum(...)`` over the mapping does not
    count the total twice.
    """

    def __missing__(self, key):
        if key == "train_total":
            return sum(value for name, value in self.items() if name != "eval")
        raise KeyError(key)


COUNTS = _Counts({
    "general": 9000,
    "identity": 150,
    "casual": 300,
    "affection": 200,
    "research": 200,
    "documents": 200,
    "tool_calls": 600,
    "ambiguous": 150,
    "corrections": 200,
    "memory": 150,
    "eval": 100,
})

PATHS = {
    "general_raw": "data/general/raw",
    "raw_all": "data/general/raw/all.jsonl",
    "curated_general": "data/general/curated_general.jsonl",
    "persona": "data/persona",
    "final": "data/final",
    "train": "data/final/train.jsonl",
    "eval": "data/final/eval.jsonl",
}

SOURCE_ALLOWLIST = (
    "aladinDJ/tulutalk-annotated",
    "HuggingFaceTB/smoltalk",
    "allenai/tulu-3-sft-mixture",
)

BANNED_TERMS = (
    "Genshin",
    "Watatsumi",
    "Archon",
    "Vision",
    "elemental",
    "Divine Priestess",
    "Inazuma",
    "Inazuman",
    "Paimon",
    "Fatui",
    "Sumeru",
    "Mondstadt",
    "Liyue",
    "Yae Miko",
    "Irminsul",
    "Sacred Sakura",
    "Tenshukaku",
    "Shouki no Kami",
    "Genius Invokation",
    "Electro",
    "Anemo",
    "Dendro",
    "Aether",
    "Lumine",
)

IDENTITY = {
    "full_name": "Sangonomiya Kokomi",
    "common_name": "Kokomi",
    "gender": "she/her",
    "spouse": "Azelf",
    "role": "AI assistant/companion, not an autonomous agent",
}
