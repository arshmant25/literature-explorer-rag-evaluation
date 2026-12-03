# Judge checks

## 1. Missing scores (judge output could not be parsed)

|                                      |   n_scored |   n_missing |
|:-------------------------------------|-----------:|------------:|
| faithfulness                         |         91 |           0 |
| answer_relevancy                     |         91 |           0 |
| llm_context_precision_with_reference |         91 |           0 |
| context_recall                       |         91 |           0 |
| factual_correctness                  |         90 |           1 |
| id_based_context_precision           |         91 |           0 |
| id_based_context_recall              |         91 |           0 |
| reference_coverage                   |         91 |           0 |

## 2. Your labels vs GPT-OSS judge

|                                         |   n |   spearman |   mean_abs_diff |   agree_at_0.5 |
|:----------------------------------------|----:|-----------:|----------------:|---------------:|
| my_faithful vs faithfulness             |  20 |      0.343 |           0.178 |           0.9  |
| my_correct vs factual_correctness       |  20 |      0.766 |           0.334 |           0.5  |
| my_correct vs reference_coverage        |  20 |      0.538 |           0.241 |           0.55 |
| my_context_has_answer vs context_recall |  20 |      0.615 |           0.208 |           0.85 |

## 3. GPT-OSS (big) vs Gemma (fast) on the same questions

|                                      |   n |   spearman |   mean_abs_diff |   agree_at_0.5 |
|:-------------------------------------|----:|-----------:|----------------:|---------------:|
| faithfulness                         |  24 |      0.692 |           0.101 |          0.958 |
| answer_relevancy                     |  24 |      0.828 |           0.048 |          0.958 |
| llm_context_precision_with_reference |  24 |      0.656 |           0.158 |          0.792 |
| context_recall                       |  24 |      0.76  |           0.076 |          0.917 |
| factual_correctness                  |  24 |      0.5   |           0.221 |          0.75  |
| id_based_context_precision           |  24 |      1     |           0     |          1     |
| id_based_context_recall              |  24 |      1     |           0     |          1     |

## 4. Same judge, fresh rerun (variance)

|                                      |   n |   spearman |   mean_abs_diff |   agree_at_0.5 |
|:-------------------------------------|----:|-----------:|----------------:|---------------:|
| faithfulness                         |  10 |      0.862 |           0.087 |            0.9 |
| answer_relevancy                     |  10 |      0.939 |           0.005 |            1   |
| llm_context_precision_with_reference |  10 |      0.997 |           0     |            1   |
| context_recall                       |  10 |      0.745 |           0.033 |            1   |
| factual_correctness                  |  10 |      0.782 |           0.102 |            1   |
| id_based_context_precision           |  10 |      1     |           0     |            1   |
| id_based_context_recall              |  10 |    nan     |           0     |            1   |
