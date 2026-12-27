#!/bin/sh
# Run from the KEQA repository root in the activated Python environment.
set -eu
PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}

"$PYTHON" -c 'from nltk.corpus import stopwords; stopwords.words("english")'
"$PYTHON" prepare_data.py
"$PYTHON" trim_names.py -f data/freebase-FB2M.txt -n data/FB5M.name.txt
"$PYTHON" augment_process_dataset.py -d data

# The three models are independent. Apply an optional common epoch cap.
set --
if [ -n "${EPOCHS:-}" ]; then
    set -- --epochs "$EPOCHS"
fi
"$PYTHON" train_detection.py --entity_detection_mode LSTM --fix_embed --gpu "$GPU" "$@"
"$PYTHON" train_entity.py --qa_mode GRU --fix_embed --gpu "$GPU" "$@"
"$PYTHON" train_pred.py --qa_mode GRU --fix_embed --gpu "$GPU" "$@"
"$PYTHON" test_main.py --gpu "$GPU"
