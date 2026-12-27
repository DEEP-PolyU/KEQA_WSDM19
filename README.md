# Knowledge Graph Embedding Based Question Answering

Xiao Huang, Jingyuan Zhang, Dingcheng Li, and Ping Li · WSDM 2019

This is the KEQA implementation for SimpleQuestions. It trains a head entity
detector, an entity embedding regressor, and a predicate embedding regressor,
then ranks candidate facts jointly. The release uses a bidirectional LSTM for
detection and bidirectional GRUs for the two regressors.

## Environment

Use standard CPython **3.14.5** with NumPy **2.5.5** and PyTorch **2.15.0**.
Run the commands from the repository root.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python --version
python -m pip install -r requirements.txt
python -m pip check
python smoke_test.py
```

The CPU smoke test uses temporary miniature data. It covers preprocessing,
training all three models, checkpoint reload, retrieval, and evaluation.
It runs offline after installation and does not measure benchmark accuracy.
The pure Python FuzzyWuzzy backend can emit a speed warning.

## Run on SimpleQuestions

```sh
python -m nltk.downloader stopwords
sh main.sh
```

The script uses the active environment. It uses CUDA device 0 when available
and otherwise runs on CPU. Set `GPU=-1` for CPU or choose another CUDA index.
By default the original validation intervals and early stopping control training.
For a short run on the full inputs, use `GPU=-1 EPOCHS=1 sh main.sh`.
Each run regenerates intermediate files and writes checkpoints in `preprocess/`.
Keep other experiments in separate directories.

On first use, `prepare_data.py` uses curl to fetch the original
[SimpleQuestions data](https://www.dropbox.com/s/9lxudhdfpfkihr1/data.zip?dl=1)
and [KG embeddings](https://www.dropbox.com/s/o5hd8lnr5c0l6hj/KGembed.zip?dl=1)
if needed. The two archives total about 1.17 GB. Allow several GB for extracted
files and intermediate results. For offline setup, put `data.zip` and
`KGembed.zip` beside `main.sh`, or supply the following extracted files.

| Directory | Required files |
| --- | --- |
| `data/` | `annotated_fb_data_train.txt`, `annotated_fb_data_valid.txt`, `annotated_fb_data_test.txt` |
| `data/` | `freebase-FB2M.txt`, `FB5M.name.txt`, `sq_glove300d.pt` |
| `preprocess/` | `entity2id.txt`, `entities_emb.bin`, `relation2id.txt`, `predicates_emb.bin` |

Keep the four KG files together. The two ID maps define the exact row order of
the two 250-dimensional float32 matrices. Shape checks alone cannot identify a
reordered map. Preprocessing preserves an existing matched set.

## Run individual stages

```sh
python prepare_data.py
python trim_names.py -f data/freebase-FB2M.txt -n data/FB5M.name.txt
python augment_process_dataset.py -d data
python train_detection.py --entity_detection_mode LSTM --fix_embed
python train_entity.py --qa_mode GRU --fix_embed
python train_pred.py --qa_mode GRU --fix_embed
python test_main.py
```

The three training commands can run independently after preprocessing.
Use `--no_cuda` or `--gpu -1` for CPU. An explicit `--epochs N` caps training
and triggers validation at the final step even on short runs. If no examples
qualify for validation (for example, no ambiguous entity names), an explicit
epoch cap saves the final model without claiming a validation score.
For evaluation with a local English stopword list, pass `--stopwords FILE`
to `test_main.py`.

## Reproducibility

- The code uses native PyTorch batching and preserves the public model layers,
  vocabulary ordering, and joint ranking weights. As in the release, word
  vocabulary counts include question text from all splits. Validation uses
  recall for detection and accuracy for the two regressors.
- Preprocessing now seeds the TransE sample and compares name strings consistently.
  Detector validation ignores padding, as at test time. A training batch with
  only one token uses running BatchNorm statistics for that step.
- Checkpoints store a state dictionary, model settings and vocabularies.
  Retrain the three models before testing. Legacy whole-model pickles and
  checkpoints from other experimental architectures are incompatible.
  The original `sq_glove300d.pt` word vectors are supported.
- The final metrics report head–predicate accuracy, head accuracy, and full
  answer accuracy including the tail. Questions predicting the same fact
  share all of its valid tails. Results may differ from older runs.

## Citation

```bibtex
@conference{Huang-etal19Knowledge,
  Title = {Knowledge Graph Embedding Based Question Answering},
  Author = {Xiao Huang and Jingyuan Zhang and Dingcheng Li and Ping Li},
  Booktitle = {ACM International Conference on Web Search and Data Mining},
  Year = {2019}
}
```
