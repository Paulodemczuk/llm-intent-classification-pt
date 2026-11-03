import unittest

from experimento import evaluate, prepare, prompts


class ExperimentTest(unittest.TestCase):
    def test_preparation_uses_only_train_for_demonstrations(self):
        rows = [
            dict(id=f"{split}-{label}-{index}", partition=split,
                 scenario="alarm", locale="pt-PT", intent=label,
                 utt=f"{split} {label} {index}")
            for split in ("train", "dev", "test")
            for label in ("alarm_set", "alarm_remove")
            for index in range(3)
        ]
        labels, targets, demos = prepare(rows, "test", 2, [42, 43])
        self.assertEqual(len(targets), 4)
        self.assertTrue(all(row["partition"] == "test" for row in targets))
        self.assertEqual(len(demos), 2)
        for group in demos.values():
            self.assertEqual(sorted(row["intent"] for row in group), labels)
            self.assertTrue(all(row["partition"] == "train" for row in group))
        self.assertEqual(prepare(rows, "test", 2, [42, 43]),
                         prepare(list(reversed(rows)), "test", 2, [42, 43]))
        zero = prompts(labels, targets[0], [])
        few = prompts(labels, targets[0], demos[42])
        self.assertEqual(zero[0], few[0])
        self.assertEqual(zero[-1], few[-1])
        self.assertEqual(len(few) - len(zero), 4)

    def test_invalid_output_is_counted_as_error(self):
        summary = evaluate(["a", "b"], [
            dict(gold="a", response=" a\n", input_tokens=10, elapsed_s=1),
            dict(gold="b", response="answer: b", input_tokens=20, elapsed_s=3),
        ])
        self.assertEqual(summary["macro_f1"], 0.5)
        self.assertEqual(summary["invalid_rate"], 0.5)
        self.assertEqual(summary["confusion"]["b"]["<invalid>"], 1)
        self.assertEqual(summary["mean_input_tokens"], 15)


if __name__ == "__main__":
    unittest.main()
