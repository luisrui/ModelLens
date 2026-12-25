import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

from module.data.loader import get_dataset_and_dataloader

ROOT = Path(__file__).resolve().parents[1]


class SplitTest(unittest.TestCase):
    def test_configs_select_and_test_on_different_splits(self):
        paths = sorted((ROOT / "config").rglob("*.yaml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(config=str(path.relative_to(ROOT))):
                cfg = yaml.safe_load(path.read_text())
                self.assertEqual(cfg["val_split_mode"], "val")
                self.assertEqual(cfg["test_split_mode"], "test")
                self.assertEqual(cfg["tau_aggregation"], "macro")

    def test_loader_rejects_training_with_a_shared_split(self):
        args = SimpleNamespace(loss_type="ensemble", is_train=True, test_split_mode="val")
        with self.assertRaisesRegex(ValueError, "both 'val'"):
            get_dataset_and_dataloader(args)


if __name__ == "__main__":
    unittest.main()
