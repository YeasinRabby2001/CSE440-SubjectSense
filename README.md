# SubjectSense: Subject Classification of Exam Questions

This project predicts the academic subject of a multiple-choice exam question. It compares ten models on 17 subjects, from Naive Bayes to BERT.

Lab project for CSE440: Natural Language Processing II, BRAC University, Fall 2026 (Group 2).

- [Notebook](notebook/Group2_24101120_24101093_23201145.ipynb)
- [Report (PDF)](report/Group2_24101120_24101093_23201145.pdf)
- [Live demo](https://huggingface.co/spaces/yeasin2003/SubjectSense)

## Results

Test set of 2,358 questions:

| Model | Representation | Accuracy | Macro F1 |
|---|---|---|---|
| Ensemble (BERT + Logistic Regression) | BERT + TF-IDF | **0.9046** | **0.8820** |
| BERT Base | BERT | 0.8982 | 0.8685 |
| Logistic Regression | TF-IDF | 0.8427 | 0.8043 |
| Bidirectional LSTM | GloVe | 0.8274 | 0.7898 |
| Bidirectional GRU | GloVe | 0.8219 | 0.7782 |
| LSTM | GloVe | 0.8210 | 0.7733 |
| Naive Bayes | TF-IDF | 0.8181 | 0.7676 |
| GRU | GloVe | 0.8121 | 0.7671 |
| Random Forest | TF-IDF | 0.7697 | 0.7241 |
| Bidirectional SimpleRNN | GloVe | 0.7651 | 0.7146 |
| SimpleRNN | GloVe | 0.6980 | 0.6413 |

![Test accuracy and macro F1 of all models](figures/model_comparison.png)

- BERT is the best single model. The ensemble gets about 15 more test questions right, and we have not tested whether this gain is statistically significant.
- Logistic Regression with TF-IDF scores above all six recurrent networks.
- Removing the answer options lowers the validation macro F1 of Logistic Regression from 0.8241 to 0.7367.

## Dataset

We use [MMLU](https://huggingface.co/datasets/cais/mmlu). The notebook downloads it, so it is not stored here. We join the three labelled parts, map the 57 subjects to 17 classes with the [official mapping](https://github.com/hendrycks/test/blob/master/categories.py), and remove duplicates.

| | Questions |
|---|---|
| Training | 10,991 |
| Validation | 2,358 |
| Test | 2,358 |
| **Total** | **15,707** |

The classes are imbalanced: philosophy has 2,265 questions and engineering has 166. We use macro F1 to choose models, and class weights for Logistic Regression, Random Forest and the recurrent networks. Questions that share a reading passage always stay in the same set.

## Repository structure

```
notebook/                    full pipeline with all outputs
report/                      final report (PDF)
report/latex/                LaTeX source of the report
results/tuning_results.csv   all validation runs
results/test_results.csv     final test scores
results/confusion_matrices/  one heatmap for each model
results/training_curves/     curves of the recurrent networks
figures/                     dataset and comparison plots
```

## How to run

The notebook was last run with Python 3.13.

```
git clone https://github.com/YeasinRabby2001/CSE440-SubjectSense.git
cd CSE440-SubjectSense
pip install -r requirements.txt
jupyter notebook
```

Open the notebook and run the cells from top to bottom, because later parts use variables from earlier parts. MMLU, GloVe and BERT are downloaded on the first run. BERT took 40 to 45 minutes for each of its three settings on a CPU, and a GPU is faster. The random seed is 42, but scores can differ slightly on other hardware.

## Team

| Member | Work |
|---|---|
| Yeasin Arafat Rabby | Data loading, EDA, split, preprocessing, TF-IDF comparison |
| Mehedi Hasan Somoy | Naive Bayes, Word2Vec, GloVe, Logistic Regression, Random Forest, SimpleRNN, Bidirectional SimpleRNN |
| Rakib Shahriar | GRU, LSTM, Bidirectional GRU, Bidirectional LSTM, BERT Base, ensemble, final comparison |

## References

- Hendrycks et al. (2021), [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
- Devlin et al. (2019), [BERT](https://aclanthology.org/N19-1423/)
- Pennington et al. (2014), [GloVe](https://aclanthology.org/D14-1162/)

The report has the full reference list.
