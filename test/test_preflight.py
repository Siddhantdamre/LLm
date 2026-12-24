import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from preflight import check_stop_labels, stop_label_share

EOS, PAD = 2, 0


def collate(rows, pad):
    """The labelling rule of DataCollatorForLanguageModeling(mlm=False) in transformers 4.46.3."""
    width = max(map(len, rows))
    ids = [r + [pad] * (width - len(r)) for r in rows]
    return {"input_ids": ids, "labels": [[-100 if t == pad else t for t in r] for r in ids]}


ROWS = [[1, 5, 6, EOS], [1, 5, 6, 7, 8, EOS]]


class Preflight(unittest.TestCase):
    def test_pad_is_eos_is_caught_with_its_cause(self):
        batch = collate(ROWS, pad=EOS)
        self.assertEqual(stop_label_share(batch, EOS), 0)
        with self.assertRaisesRegex(ValueError, "pad_token the same as eos_token"):
            check_stop_labels(batch, EOS)

    def test_truncation_is_caught_with_its_cause(self):
        with self.assertRaisesRegex(ValueError, "truncated"):
            check_stop_labels(collate([r[:4] for r in ROWS], pad=PAD), EOS)

    def test_separate_pad_token_passes(self):
        self.assertEqual(check_stop_labels(collate(ROWS, pad=PAD), EOS), 1)


if __name__ == "__main__":
    unittest.main()
