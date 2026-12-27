# DLC Assignment 2 - project files
Datasets (not included): put `PhiUSIIL_Phishing_URL_Dataset.csv` in `data_url/` and the `preprocessed` folder of HDFS_v1 in `data_hdfs/`.

Install: `pip install -r requirements.txt jupyter`

Run order: `01_urls_baseline` -> `02_char_cnn` -> `03_redteam` -> `04_hdfs_rnn` -> `05_handover` (01 creates `results/urls.pkl`, which 02 and 03 need).

- `nets.py` - CNN and LSTM in NumPy, training loop; `python nets.py` runs the gradient check
- `predict.py` - `python predict.py input.csv output.csv`, input has a column `url` or `events`
- `run_nb.py` - the small script that executed the attached notebooks without Jupyter
- `to_pytorch.py` - the same models in PyTorch, converts the weights to `.pt`; not run yet
- `models/` - weights, vocabularies, baselines and validation thresholds
