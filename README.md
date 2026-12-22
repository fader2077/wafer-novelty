# Detecting wafer defects the model has never seen

Most work on wafer maps asks how well a model sorts known defect patterns. This project asks a
different question: when a process fault produces a pattern that was not in the training data, does
the model notice?

It uses the 172,950 labelled wafers of WM-811K. Each of the eight defect patterns takes one turn as
the unseen defect: it is removed from training and validation and appears only in the test set.
Wafers from the same lot always stay on the same side of the split.

## What was found

| Question | Answer |
| --- | --- |
| Is known-defect accuracy unrelated to finding new defects? | No. The two are positively correlated (Spearman 0.62, 95% interval 0.29 to 0.82). |
| Does a frozen DINOv3 beat a small CNN trained on the task? | No. It was better on 3 of 8 patterns; mean AUROC was 0.079 lower than the best CNN score. |
| Does adding the two feature distances help? | Not shown. On five new seeds it was better on 5 of 8 patterns, and the interval includes zero. |

The rules for these three answers were committed before the runs they judge
([docs/PREREG.md](docs/PREREG.md)). All three hypotheses failed.

One observation was not registered in advance, but it repeated on five new seeds. If reviewers can
look at only 1% of wafers, ranking by distance in the CNN's feature space finds far more unseen
defects than ranking by the same CNN's softmax confidence: 28.9% against 5.3%, and higher for all
eight patterns. The gap in AUROC is smaller and its interval includes zero.

Full tables, including the patterns where each method does worse: [results/SUMMARY.md](results/SUMMARY.md).

## Reproduce

Python 3.11 and an NVIDIA GPU are needed. One cell of the experiment takes about 14 seconds on an
RTX 4090.

1. Install the packages: `pip install -r requirements.txt`
2. Put `LSWMD.pkl` (about 2.1 GB) in `data/raw/`. The copy used here came from
   [this mirror](https://huggingface.co/datasets/lslattery/wafer-defect-detection).
3. Run:

```
python -m src.load
python -m src.features
python -m src.run --seeds 0 1 2
python -m src.run --seeds 3 4 5 6 7 --out fusion.csv
python -m src.analyze
python -m pytest tests
```

The dataset is a third-party pickle file, and unpickling can run arbitrary code. `src/load.py`
only accepts the few pandas and numpy types the file needs and refuses everything else.

## Limits

- Holding out a known pattern simulates a new defect. It is not a real process excursion.
- WM-811K labels are noisy, and the classes are very uneven: Near-full has only 149 wafers.
- The new seeds change the lot split and the initialisation, but the data is the same. No second
  dataset was tested.
- Hand-made density features scored poorly partly because cosine distance ignores overall density.

## Data

M.-J. Wu, J.-S. R. Jang, and J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity
Ranking for Large-Scale Data Sets," *IEEE Transactions on Semiconductor Manufacturing*, 28(1), 2015.
