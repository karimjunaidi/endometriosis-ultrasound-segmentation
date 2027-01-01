# Endometriosis lesions on ultrasound: does the model rely on the doctors' marks?

Doctors often put small crosses on an ultrasound scan to measure a lesion. Those crosses stay on the saved image. A model trained on such scans could learn to look for the crosses instead of the lesion, and then do worse on scans nobody has measured yet.

![Left: an ultrasound scan with the doctors' yellow measuring marks on a lesion. Right: the same scan with the doctors' outline and the model's outline, which nearly match.](images/example_scan.png)

*Left: the yellow crosses and dotted lines are the doctors' marks. Right: the doctors' outline and the model's. This scan scores a Dice of 0.928, the same as the typical (median) scan. The model never saw this patient in training. Scan from [Liu et al.](https://doi.org/10.6084/m9.figshare.31927908), CC0.*

I trained a U-Net to outline endometriosis lesions, then tested whether it depends on those marks.

**Short answer:** not overall. Erasing the marks cost 0.010 Dice on average (95% interval 0.003 to 0.019). Tiny lesions seemed to lose more, and they are also where the model is weakest.

*A student research project, not for clinical use.*

## Results

Dice measures how well the model's outline overlaps the doctors' outline: 1 is a perfect match, 0 is no overlap.

### How good is the model?

Every patient was tested once, by a model that never saw them (5-fold cross-validation, split by patient).

| | Dice |
|---|---|
| **Average of the 5 folds** | **0.852** |
| Lowest and highest fold | 0.813 and 0.895 |
| Typical (median) scan | 0.928 |

Most scans go well, but 49 of 737 score below 0.5. Size matters most:

| Lesion size | Scans | Average Dice | Below 0.5 |
|---|---|---|---|
| Under 3% of the scan | 52 | 0.507 | 22 |
| 3 to 10% | 287 | 0.849 | 16 |
| Over 10% | 398 | 0.902 | 11 |

### Does it rely on the marks?

I tested the same models on changed versions of the 447 scans that have marks:

| Version | Average Dice |
|---|---|
| A. Original scan | 0.848 |
| B. Marks erased | 0.836 |
| C. Control: same-sized spots erased where there are no marks | 0.846 |

Erasing something always damages the picture a little, so the fair comparison is **C − B = 0.010 [0.003, 0.019]**. Before running the test, I set 0.02 as the smallest drop I would call "relying on the marks". The effect is real but below that line.

- **Tiny lesions** (under 3% of the scan) lost 0.076 [0.019, 0.157]. That is only 36 scans from 23 patients, so it's a clue, not proof.
- **Fake marks** placed around a wrong area did not pull the prediction there on average (360 scans).

### Do bigger images help?

Shrinking the scans could hide small lesions, so I also trained at 768×576 instead of 512×384. Validation Dice was 0.011 **lower** on average after three folds, so I stopped, as planned beforehand, and kept the smaller size.

## How it works

- **Data:** 781 scans. I removed 18 taken with a different type of probe, 1 showing only a fibroid, and 25 exact copies. That leaves 737 scans from 214 patients.
- **Model:** a U-Net with 7.8 million weights, written in PyTorch. Input is one greyscale scan at 512×384, and the loss is cross-entropy plus Dice.
- **Training:** 60 epochs per fold on a free GPU, with random rotation, zoom, mirroring, brightness, contrast and noise.
- **Intervals:** 95% bootstrap, drawing patients rather than scans, because scans of the same patient look alike.

## Limits

- All patients have confirmed endometriosis, so this model outlines lesions. It can't say whether someone has the disease.
- The data comes from one public dataset. I haven't tested the model on scans from anywhere else.
- The marks were located partly by a small helper model and corrected by eye. A few may be left, and 9 scans were left out because their marks couldn't be located reliably.
- Each model was trained once. Training again would give slightly different scores.

## Earlier work

- The idea is not new. [Lin et al. (2024)](https://arxiv.org/abs/2403.06748) showed that measuring marks can act as a shortcut when outlining structures in medical images, and [Mikolaj et al. (2023)](https://arxiv.org/abs/2303.13918) studied how to remove them from fetal ultrasound. I didn't find this test done for endometriosis.
- [hamza3e/endo-us-segmentation](https://github.com/hamza3e/endo-us-segmentation) trained nnU-Net on the same dataset and reached 0.915 on one group of 43 test patients. My fold 1 uses the same patients and scores 0.895. The setups differ slightly, so it's a rough comparison.

## Notebooks

| Notebook | What it does |
|---|---|
| `01` to `03` | Explore the scans, the labels, and what could confuse a model |
| `04` | Clean the data and split it by patient |
| `05`, `05b` | Build the U-Net and train all five folds |
| `06` | Test whether the marks matter |
| `07` | Try bigger images |

The notebooks run on Google Colab. Apart from a few examples in the pictures, the scans are not in this repository: download them from Figshare, [doi:10.6084/m9.figshare.31927908](https://doi.org/10.6084/m9.figshare.31927908) (Liu et al., *Ultrasound Benchmark Dataset for Automatic Segmentation of Endometriotic Lesions*).

Other files: `data/` has the folds and the location of every mark, and `results/` has the Dice score of every scan. The trained models are too big to include, so notebook `06` needs the ones from `05` and `05b`.

## About

Made by Karim Al Junadi, Data & Business Analytics student at IE University. I planned the project, ran the experiments and interpreted the results. The code was written with the help of AI (Claude).
