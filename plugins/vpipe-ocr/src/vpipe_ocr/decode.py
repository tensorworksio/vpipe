"""Text from the per-position character probabilities of an OCR model."""

import numpy as np
import numpy.typing as npt


def probabilities(scores: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """`scores` (N, T, C) as probabilities over the C characters of each position.

    Most models end with a softmax: their scores are returned as they are. Others
    output logits, whose positions don't sum to 1: they go through a softmax here.
    """
    if np.allclose(scores.sum(axis=-1), 1, atol=1e-3) and (scores >= 0).all():
        return scores
    shifted = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs = shifted / shifted.sum(axis=-1, keepdims=True)
    return probs.astype(np.float32)


def decode(
    probs: npt.NDArray[np.float32], alphabet: str, pad: str = "", ctc: bool = False
) -> list[tuple[str, float]]:
    """The text read in each of N rows of (N, T, C) probabilities, with its score.

    Each position reads its most likely character of `alphabet` (C characters).
    With `ctc`, a character repeated on the next positions is read once, as CTC
    models (PaddleOCR, CRNN, ...) need. Then the `pad` character, which fixed-slot
    models write after the text and CTC models between characters (the blank), is
    dropped. The score is the mean probability of the characters kept, or 0 for an
    empty text.
    """
    # (N, T): each row is an array of T positions
    best: np.ndarray[tuple[int, int], np.dtype[np.intp]] = probs.argmax(axis=-1)
    confidence: np.ndarray[tuple[int, int], np.dtype[np.float32]] = probs.max(axis=-1)
    texts: list[tuple[str, float]] = []
    for indices, scores in zip(best, confidence):
        keep = np.ones(len(indices), dtype=bool)
        if ctc:
            keep[1:] = indices[1:] != indices[:-1]
        chars = [(alphabet[i], s) for i, s, k in zip(indices, scores, keep) if k]
        chars = [(char, score) for char, score in chars if char != pad]
        text = "".join(char for char, _ in chars)
        score = float(np.mean([score for _, score in chars])) if chars else 0.0
        texts.append((text, score))
    return texts
