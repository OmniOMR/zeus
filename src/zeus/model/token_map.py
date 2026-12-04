from pathlib import Path

from ..data.zeus_dataset import ZeusDatasetSample

SPECIAL_TOKENS = ["<bos>", "<eos>", "<pad>", "<unk>"]
"""The tokens every map starts with, in this order, at indices 0 to 3.

This is the layout of the MuSViT comparison harness that Zeus 2 grew out of,
kept so that its checkpoints import without reordering a single row of the
embedding and output layers. Zeus 1 used a different one — a shared
`<bos/eos>` and no padding — which is one of the marks of a Zeus 1 snapshot.
"""


class TokenMap:
    """Maps model output indexes to LMX tokens and vice versa."""

    def __init__(
        self,
        tokens: list[str],
        bos_token_index: int,
        eos_token_index: int,
        padding_token_index: int,
        unknown_token_index: int,
    ):
        """Use static methods to load or create token maps,
        instead of using the constructor directly."""

        # check invariants about the input
        assert len(set(tokens)) == len(tokens), "Token vocabulary may not contain duplicates"
        assert all(token == token.strip() for token in tokens), (
            "Tokens must not contain whitespace at the start and end"
        )
        for index in (bos_token_index, eos_token_index, padding_token_index, unknown_token_index):
            assert 0 <= index < len(tokens)

        self.tokens = tokens
        """Ordered list of LMX tokens. Position of the token
        in the list defines its index in the zeus output layer."""

        self.inverted_lookup_map: dict[str, int] = {
            token: index for index, token in enumerate(self.tokens)
        }
        """Dictionary that can be used to get index for a token fast."""

        self.bos_token = tokens[bos_token_index]
        """BOS (beginning of sequence) token, used as the first input token
        into the autoregressive decoder."""

        self.bos_token_index = bos_token_index
        """Index of the BOS (beginning of sequence) token"""

        self.eos_token = tokens[eos_token_index]
        """EOS (end of sequence) token, produced by the autoregressive
        decoder when the generation of output is complete."""

        self.eos_token_index = eos_token_index
        """Index of the EOS (end of sequence) token"""

        self.padding_token = tokens[padding_token_index]
        """Padding token, filling the sequences of a batch up to the longest
        one. Never a training target, and never predicted."""

        self.padding_token_index = padding_token_index
        """Index of the padding token"""

        self.unknown_token = tokens[unknown_token_index]
        """Unknown token, used when training/finetuning data contains
        unknown token that cannot be encoded (out of vocabulary token)."""

        self.unknown_token_index = unknown_token_index
        """Index of the unknown (out of vocabulary token) token"""

    @staticmethod
    def with_special_tokens(lmx_tokens: list[str]) -> "TokenMap":
        """A map of the special tokens followed by the given LMX tokens."""
        return TokenMap(
            tokens=SPECIAL_TOKENS + lmx_tokens,
            bos_token_index=SPECIAL_TOKENS.index("<bos>"),
            eos_token_index=SPECIAL_TOKENS.index("<eos>"),
            padding_token_index=SPECIAL_TOKENS.index("<pad>"),
            unknown_token_index=SPECIAL_TOKENS.index("<unk>"),
        )

    def token_to_index(self, token: str, allow_unknown_tokens=False) -> int:
        """Converts a LMX token to model feature index"""
        index = self.inverted_lookup_map.get(token)

        if index is None:
            if allow_unknown_tokens:
                return self.unknown_token_index
            else:
                raise Exception(f"Token '{token}' is not known to the model.")

        return index

    def index_to_token(self, index: int) -> str:
        """Decodes a model index into a LMX token"""
        if index >= 0 and index < len(self.tokens):
            return self.tokens[index]
        else:
            raise Exception(f"Given index {index} is out of range of known tokens.")

    def lmx_to_indices(self, lmx: str, allow_unknown_tokens=False) -> list[int]:
        """Encodes an LMX string into token indices, without BOS and EOS"""
        return [self.token_to_index(token, allow_unknown_tokens) for token in lmx.split()]

    def indices_to_lmx(self, indices: list[int]) -> str:
        """Decodes a 1D sequence of token indices to an LMX string.

        The sequence ends at its first EOS, which is where generation ends;
        BOS and padding are the model's own bookkeeping and are dropped.
        """
        tokens: list[str] = []
        for index in indices:
            if index == self.eos_token_index:
                break
            if index in (self.bos_token_index, self.padding_token_index):
                continue
            tokens.append(self.index_to_token(index))
        return " ".join(tokens)

    def __len__(self) -> int:
        """Returns the number of tokens in the map, which corresponds
        exactly to the size of the model's output layer."""
        return len(self.tokens)

    @staticmethod
    def create_from_dataset(samples: list[ZeusDatasetSample]) -> "TokenMap":
        """Creates a map for only those tokens that are present in the
        given (training) dataset. Useful when training a new model.

        Tokens are indexed in the order they are first seen, so the same
        samples in the same order always give the same map."""
        lmx_tokens: dict[str, None] = {}
        for sample in samples:
            for token in sample.lmx.split():
                if token not in SPECIAL_TOKENS:
                    lmx_tokens[token] = None
        return TokenMap.with_special_tokens(list(lmx_tokens))

    @staticmethod
    def create_for_full_lmx_vocabulary() -> "TokenMap":
        """Creates a map for all the tokens in the LMX vocabulary,
        as defined by the LMX package. May change version to version
        so still needs to be persisted."""
        import lmx.tokenization.vocabulary

        return TokenMap.with_special_tokens(list(lmx.tokenization.vocabulary.ALL_TOKENS))

    @staticmethod
    def load_from_file(file_path: Path) -> "TokenMap":
        """Loads token map from a txt file with one token per line
        ordered in the order the tokens are indexed."""
        tokens = [token.strip() for token in file_path.read_text().splitlines()]

        if tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError(
                f"The token map {file_path} does not start with "
                + f"{' '.join(SPECIAL_TOKENS)}, so it was not written by Zeus 2."
            )
        return TokenMap.with_special_tokens(tokens[len(SPECIAL_TOKENS) :])

    @staticmethod
    def load_from_model_folder(model_folder_path: Path) -> "TokenMap":
        """Loads token map from a stored model, given its folder path"""
        return TokenMap.load_from_file(model_folder_path / "token_map.txt")

    def write_to_model_folder(self, model_folder_path: Path):
        """Writes the token map into a model folder"""
        self.write_to_file(model_folder_path / "token_map.txt")

    def write_to_file(self, file_path: Path):
        """Persists this map in a txt file"""
        with open(file_path, "w") as file:
            for token in self.tokens:
                file.write(token + "\n")
