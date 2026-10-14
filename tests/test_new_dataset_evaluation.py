import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from module.data.dataset import _pack_dataset_input, _setup_dataset_id_vecs
from module.model.MLP import ModelLens


class NewDatasetInputTest(unittest.TestCase):
    def test_unseen_dataset_uses_dropout_unknown_id_and_real_description(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "train").mkdir()
            with open(data_dir / "train" / "train_datasets.json", "w", encoding="utf-8") as f:
                json.dump({"seen-a": 0, "seen-b": 1}, f)

            local_datasets = {"new-dataset": 0, "seen-a": 1}
            id_vecs, num_global, unknown_id = _setup_dataset_id_vecs(
                local_datasets, str(data_dir), "new_dataset_evaluation",
            )
            descriptions = np.array([[0.9, 0.8], [0.1, 0.2]], dtype=np.float32)

            self.assertEqual(num_global, 3)
            self.assertEqual(unknown_id, num_global + 1)
            self.assertEqual(int(id_vecs[0, 0]), unknown_id)
            self.assertEqual(int(id_vecs[1, 0]), 0)
            np.testing.assert_allclose(
                _pack_dataset_input(id_vecs, descriptions, 0),
                np.array([unknown_id, 0.9, 0.8], dtype=np.float32),
            )

    def test_model_consumes_direct_description_and_keeps_legacy_lookup(self):
        model = ModelLens.__new__(ModelLens)
        nn.Module.__init__(model)
        model.use_dataset_id_emb = True
        model.use_dataset_desc_emb = True
        model.dataset_id_dropout_rate = 0.0
        model.dataset_id_emb_dim = 2
        model.dataset_desp_emb_dim = 2
        model.dataset_emb_dim = 4
        model.unk_dataset_id = 4
        model.dataset_id_embedding = nn.Embedding(5, 2)
        model.register_buffer(
            "dataset_desc_matrix",
            torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.0, 0.0], [0.0, 0.0]]),
        )
        model.eval()

        packed = torch.tensor([[4.0, 0.9, 0.8], [0.0, 0.6, 0.7]])
        encoded = model._encode_dataset(packed)
        torch.testing.assert_close(encoded[:, 2:], packed[:, 1:])

        legacy = model._encode_dataset(torch.tensor([[0.0]]))
        torch.testing.assert_close(legacy[:, 2:], torch.tensor([[0.1, 0.2]]))

        with self.assertRaisesRegex(ValueError, "expected 2"):
            model._encode_dataset(torch.tensor([[4.0, 0.9, 0.8, 0.7]]))


if __name__ == "__main__":
    unittest.main()
