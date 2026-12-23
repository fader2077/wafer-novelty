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

## Does it hold on a second dataset?

Partly. The observation was tested on MixedWM38 with rules committed before training
([docs/PREREG.md](docs/PREREG.md), addendum 2). A wafer is flagged when its score passes the 99th
percentile of known validation wafers; the table shows the share of unseen defects flagged.

| Unseen defects | Softmax confidence | Feature distance | Higher for | Registered claim |
| --- | ---: | ---: | ---: | --- |
| 29 mixed patterns, after training on single ones | 29.6% | 52.7% | 26 of 29 | Supported |
| 8 single patterns, each held out in turn | 25.4% | 40.8% | 5 of 8 | Not supported (6 needed) |

**Blind spot:** when Edge-Ring is the unseen pattern, every score flags 0% of it on this dataset, and
all three rank it, on average, as more normal than the known wafers. On WM-811K the same distance score
flagged 70% to 77% of it. A threshold that works on one fab's data cannot be assumed to work on another's.

All 37 patterns: [results/MIXED.md](results/MIXED.md) (in Chinese).

## Can it run on an ordinary CPU?

Yes, with the full reference set. On WM-811K with three more seeds, and rules committed first
(addendum 3):

| Setup | Unseen defects flagged | Time per wafer | Registered claim |
| --- | ---: | ---: | --- |
| FP32 network, all 34,541 reference wafers | 40.8% | 2.1 ms | Baseline |
| INT8 network, all reference wafers | 40.7% | 1.5 ms | No loss: supported |
| INT8 network, 966 reference wafers | 33.3% | 0.4 ms | No loss: not supported |

Static INT8 quantization made the file 3.9 times smaller and the network 2.6 times faster without
hurting detection. Cutting the reference set did hurt, by up to 23 points for Random. It is also not
needed: the full set takes 35 MB and 1.1 ms. Times are medians on one thread of an Intel i7-13700;
nothing was run on an edge device. Details: [results/DEPLOY.md](results/DEPLOY.md) (in Chinese).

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
python -m src.mixed
python -m src.mixed report
python -m src.deploy
python -m src.deploy speed
python -m src.deploy report
python -m pytest tests
```

For the second dataset, save
[`Wafer_Map_Datasets.npz`](https://huggingface.co/datasets/FaisalMohammad/wm38k) (412 MB) as
`data/raw/MixedWM38.npz`. Set `GPU_DUTY=0.35` to let the GPU rest during training: on an RTX 4090 this
cut power from about 250 W to 70 W and made training about four times slower.

WM-811K comes as a third-party pickle file, and unpickling can run arbitrary code. `src/load.py`
only accepts the few pandas and numpy types the file needs and refuses everything else.

## Limits

- Holding out a known pattern simulates a new defect. It is not a real process excursion.
- WM-811K labels are noisy, and the classes are very uneven: Near-full has only 149 wafers.
- The new seeds change the lot split and the initialisation, but the data is the same.
- MixedWM38 has no lot numbers, so its split is random by wafer. Some of its maps were generated by a
  GAN and are not marked, so similar maps may fall on both sides of the split.
- Hand-made density features scored poorly partly because cosine distance ignores overall density.

## Data

M.-J. Wu, J.-S. R. Jang, and J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity
Ranking for Large-Scale Data Sets," *IEEE Transactions on Semiconductor Manufacturing*, 28(1), 2015.

J. Wang, C. Xu, Z. Yang, J. Zhang, and X. Li, "Deformable Convolutional Networks for Efficient
Mixed-Type Wafer Defect Pattern Recognition," *IEEE Transactions on Semiconductor Manufacturing*, 2020.
