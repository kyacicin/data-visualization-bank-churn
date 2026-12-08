# Bank customer churn: data management and frequency distributions

This entry continues the [project proposal](01_research_question.md). I used the [Microsoft-hosted CSV](https://synapseaisolutionsa.z13.web.core.windows.net/data/bankcustomerchurn/churn.csv), verified its SHA-256 hash, and ran the reproducible [Python program](course1_analysis.py). The file contains 10,000 customer rows. For this assignment, I created three managed explanatory variables: **Age group**, **Activity**, and **Product group**. I also labeled the binary response **Exit status**. Invalid or missing raw values are left missing; none occurred in these four fields.

Age was binned into five non-overlapping groups. `IsActiveMember` was relabeled as Inactive or Active. Product counts 3 and 4 were combined because those categories have only 266 and 60 customers separately. The group is a descriptive recode and does not imply that three and four products are behaviorally identical.

## Program output: frequency tables

| Age group | Customers | Percent |
|---|---:|---:|
| 18–29 | 1,641 | 16.41% |
| 30–39 | 4,346 | 43.46% |
| 40–49 | 2,618 | 26.18% |
| 50–59 | 869 | 8.69% |
| 60+ | 526 | 5.26% |

| Activity | Customers | Percent |
|---|---:|---:|
| Inactive | 4,849 | 48.49% |
| Active | 5,151 | 51.51% |

| Product group | Customers | Percent |
|---|---:|---:|
| One | 5,084 | 50.84% |
| Two | 4,590 | 45.90% |
| Three or four | 326 | 3.26% |

The largest age band is 30–39, with 43.46% of records; the 60+ group is smallest at 5.26%. Activity is nearly evenly split. About half have one product and only 3.26% have three or four. The response is imbalanced: **2,037 (20.37%) exited** and **7,963 (79.63%) were retained**. There are no missing values in the four analyzed raw fields. These frequencies describe this file only; its source does not document how the customers were sampled.

*Preparation note: text and code were drafted with AI assistance; counts were generated from the linked CSV.*
