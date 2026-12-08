# Bank customer churn: univariate and bivariate graphs

This entry continues the [project proposal](01_research_question.md) and [data management summary](02_data_management.md). The reproducible [Python program](course1_analysis.py) reads the same 10,000-row [Microsoft-hosted teaching file](https://synapseaisolutionsa.z13.web.core.windows.net/data/bankcustomerchurn/churn.csv) and creates the following labeled graphs.

## Individual variables

![Figure 1. Number of customers in each age group](figures/age_groups.png)

**Figure 1.** The age distribution is centered on 30–39 (4,346 customers); the 50–59 and 60+ groups are much smaller.

![Figure 2. Number of retained and exited customers](figures/exit_status.png)

**Figure 2.** Exit is the minority outcome: 2,037 exited and 7,963 were retained. The unequal class sizes matter when interpreting any later prediction accuracy.

![Figure 3. Number of inactive and active customers](figures/activity.png)

**Figure 3.** Activity is nearly balanced: 4,849 inactive and 5,151 active.

![Figure 4. Number of customers by product group](figures/product_groups.png)

**Figure 4.** Three or four products is uncommon (326 customers), so estimates for this group should be interpreted cautiously.

## Relationship between age and exit

![Figure 5. Observed exit percentage by age group](figures/age_exit_rate.png)

**Figure 5.** The observed exit percentage rises from **7.6%** at ages 18–29 to **56.0%** at ages 50–59, then falls to **27.9%** at 60+. Thus, the data support an age association but not a simple steadily increasing pattern. The plot is descriptive; the dataset does not establish why the groups differ or whether the pattern would hold in another bank.

*Preparation note: text, code, and graphs were drafted with AI assistance; numbers were checked against the program output.*
