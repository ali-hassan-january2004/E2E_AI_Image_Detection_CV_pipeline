from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.train import fit


class TestTraining(unittest.TestCase):
    def test_fit_saves_best_checkpoint_and_history(self):
        torch.manual_seed(7)
        images = torch.randn(8, 3, 2, 2)
        labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=4)
        model = nn.Sequential(nn.Flatten(), nn.Linear(12, 2))

        with TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            with (
                patch.object(config, "OUT_DIR", output_dir),
                patch("src.train.device", return_value="cpu"),
            ):
                best_auc = fit(model, "smoke", loader, loader, epochs=1, lr=1e-2)

            self.assertTrue((output_dir / "smoke.pt").is_file())
            history = pd.read_csv(output_dir / "history_smoke.csv")

        self.assertEqual(len(history), 1)
        self.assertGreaterEqual(best_auc, 0.0)
        self.assertLessEqual(best_auc, 1.0)


if __name__ == "__main__":
    unittest.main()
