Keep the datasets in separate folders here; this directory is git-ignored.

- `cifake/`: local development and training dataset, with its original train/test folders.
- `tiny_genimage/`: optional local cache for the Hugging Face Parquet shards; the project can stream the dataset directly without downloading all shards.

Complete model selection and threshold selection using CIFAKE train/validation only, keeping CIFAKE's official test split untouched. Use Tiny-GenImage's Hugging Face validation split as a separate external evaluation set and report metrics by generator. Do not tune on that external split. The Hugging Face release does not provide an official test split. Keep the two sources separate and retain generator IDs when evaluating.

## Stream Tiny-GenImage from Hugging Face

Tiny-GenImage can be streamed directly; you do not need to download all Parquet shards first. The [Hugging Face dataset page](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) lists about 35,000 images in Parquet shards (28,000 train and 7,000 validation), with an approximately 8.36 GB full download. It is licensed CC BY-NC-SA 4.0; check the dataset card and license before using or redistributing it.

Install project requirements, then create the streaming loaders:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

```python
from src.dataset import create_tiny_genimage_dataloaders

train_loader, validation_loader = create_tiny_genimage_dataloaders()
batch = next(iter(train_loader))
images = batch["image"]
labels = batch["label"]       # real=0, fake/AI=1
generators = batch["generator"]  # retained for generator-aware evaluation
```

Streaming fetches data over the network as it is iterated. The example uses the train split; the evaluation notebook uses the validation split as an untouched external evaluation set. Do not describe that validation split as an official test split.

For offline use instead, download the Parquet shards from the dataset page into `data\raw\tiny_genimage\data\`. That folder is git-ignored.
