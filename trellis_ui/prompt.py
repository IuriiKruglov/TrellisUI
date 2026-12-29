"""
Trellis UI - reads a text prompt the way TRELLIS' text models want it: with the text encoder of CLIP ViT-L/14.

Part of the engine, runs in its own Python 3.11. It saves the large transformers package: the results are the same as
those of transformers.CLIPTokenizerFast and transformers.CLIPTextModel.

Authors: Iurii Kruglov, Claude (Anthropic)
License: GPL-3.0-or-later. Vocabulary and word splitting follow clip/simple_tokenizer.py from openai/CLIP
(MIT, see licenses/CLIP.txt).
"""
import gzip
import itertools
import re
import unicodedata

LENGTH = 77                                           # tokens the network reads, with a start and an end token
START, END = 49406, 49407
ENDINGS = re.compile("'s|'t|'re|'ve|'m|'ll|'d")


def split(text):
    """Words, single digits and runs of signs. Endings such as 's count as words of their own."""
    def kind(letter):
        return "space" if letter.isspace() else {"L": "word", "N": "digit"}.get(unicodedata.category(letter)[0], "sign")

    text, position = unicodedata.normalize("NFC", text).lower(), 0
    while position < len(text):
        first, end = kind(text[position]), position + 1
        ending = ENDINGS.match(text, position)
        if ending:
            end = ending.end()
        elif first != "digit":
            while end < len(text) and kind(text[end]) == first:
                end += 1
        if first != "space":
            yield text[position:end]
        position = end


class Tokenizer:
    """Turns text into token numbers by byte pair encoding: the most common pair of neighbours is joined first."""

    def __init__(self, vocabulary):
        merges = gzip.open(vocabulary, "rt", encoding="utf-8").read().split("\n")[1:49152 - 256 - 2 + 1]
        merges = [tuple(line.split()) for line in merges]
        # every byte gets a printable letter: itself, or one from 256 on
        printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
        others = (byte for byte in range(256) if byte not in printable)
        self.letters = {byte: chr(byte) for byte in printable}
        self.letters.update({byte: chr(256 + i) for i, byte in enumerate(others)})
        singles = list(self.letters.values())
        self.numbers = {piece: i for i, piece in enumerate(
            itertools.chain(singles, (letter + "</w>" for letter in singles), map("".join, merges)))}
        self.ranks = {pair: i for i, pair in enumerate(merges)}

    def pieces(self, word):
        parts = [self.letters[byte] for byte in word.encode("utf-8")]
        parts[-1] += "</w>"
        while len(parts) > 1:
            pair = min(itertools.pairwise(parts), key=lambda pair: self.ranks.get(pair, len(self.ranks)))
            if pair not in self.ranks:
                break
            joined, i = [], 0
            while i < len(parts):
                if tuple(parts[i:i + 2]) == pair:
                    joined.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    joined.append(parts[i])
                    i += 1
            parts = joined
        return parts

    def __call__(self, text):
        numbers = [self.numbers[piece] for word in split(text) for piece in self.pieces(word)][:LENGTH - 2]
        return [START, *numbers, *[END] * (LENGTH - 1 - len(numbers))]


def encode(texts, weights, vocabulary):
    """One row of 77 x 768 features per text. Runs on the CPU, that takes about a second."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    w = {name.removeprefix("text_model."): value.float() for name, value in load_file(str(weights)).items()
         if value.is_floating_point()}

    def linear(name, x):
        return F.linear(x, w[f"{name}.weight"], w[f"{name}.bias"])

    def normed(name, x):
        return F.layer_norm(x, x.shape[-1:], w[f"{name}.weight"], w[f"{name}.bias"])

    tokenizer = Tokenizer(vocabulary)
    tokens = torch.tensor([tokenizer(text) for text in texts])
    x = w["embeddings.token_embedding.weight"][tokens] + w["embeddings.position_embedding.weight"]
    for i in range(12):
        layer = f"encoder.layers.{i}"
        y = normed(f"{layer}.layer_norm1", x)
        q, k, v = (linear(f"{layer}.self_attn.{name}_proj", y).unflatten(-1, (12, 64)).transpose(1, 2)
                   for name in "qkv")
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + linear(f"{layer}.self_attn.out_proj", y.transpose(1, 2).flatten(2))
        y = linear(f"{layer}.mlp.fc1", normed(f"{layer}.layer_norm2", x))
        x = x + linear(f"{layer}.mlp.fc2", y * torch.sigmoid(1.702 * y))
    return normed("final_layer_norm", x)
