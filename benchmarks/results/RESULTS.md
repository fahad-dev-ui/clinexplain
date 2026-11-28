# Benchmark results

30 test patients per dataset, 3 counterfactuals each, seed 0.

## Models

| dataset   |    n |   features |   test_auc |
|:----------|-----:|-----------:|-----------:|
| synthetic | 3000 |          9 |      0.718 |
| breast    |  569 |         30 |      0.992 |

## Counterfactuals

Higher is better: found, validity, in_range, diversity. Lower is better: proximity, sparsity, nn_distance, seconds.

| dataset   | method         |   found |   validity |   proximity |   sparsity |   in_range |   nn_distance |   diversity |   seconds |
|:----------|:---------------|--------:|-----------:|------------:|-----------:|-----------:|--------------:|------------:|----------:|
| breast    | DiCE (genetic) |   1     |      0.933 |      50.96  |     27.822 |      0.733 |        23.47  |      53.582 |     0.079 |
| breast    | DiCE (random)  |   1     |      1     |      12.811 |      2.511 |      0.778 |        27.524 |      13.933 |     0.165 |
| breast    | clinexplain    |   1     |      1     |       5.471 |      2.989 |      0.867 |        20.524 |       9.778 |     0.269 |
| synthetic | DiCE (genetic) |   0.967 |      0.967 |       7.982 |      5.73  |      1     |         2.976 |       6.111 |     0.537 |
| synthetic | DiCE (random)  |   1     |      1     |       5.905 |      1.978 |      0.911 |         5.025 |       6.25  |     0.08  |
| synthetic | clinexplain    |   1     |      1     |       3.879 |      2.344 |      0.967 |         4.188 |       6.621 |     0.086 |

## Feature attributions

Higher is better: faithfulness_top3 (drop in predicted-class probability when the top-3 features are reset to the other class's median), stability (Spearman rank correlation under small noise). The random control shows the faithfulness of picking features at random.

| dataset   | method                  |   faithfulness_top3 |   stability |   seconds_per_patient |
|:----------|:------------------------|--------------------:|------------:|----------------------:|
| synthetic | clinexplain sensitivity |               0.308 |       0.965 |                 0.01  |
| synthetic | SHAP (TreeExplainer)    |               0.247 |       0.987 |                 0     |
| synthetic | LIME                    |               0.178 |       0.947 |                 0.008 |
| synthetic | random (control)        |               0.104 |     nan     |                 0     |
| breast    | clinexplain sensitivity |               0.72  |       0.991 |                 0.032 |
| breast    | SHAP (TreeExplainer)    |               0.805 |       0.973 |                 0     |
| breast    | LIME                    |               0.774 |       0.584 |                 0.015 |
| breast    | random (control)        |               0.099 |     nan     |                 0     |
