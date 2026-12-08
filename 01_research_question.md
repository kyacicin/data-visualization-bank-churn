# Bank customer age and observed churn: project proposal

## Data and question

I use the 10,000-row [bank customer churn CSV hosted by Microsoft](https://synapseaisolutionsa.z13.web.core.windows.net/data/bankcustomerchurn/churn.csv) for its [Fabric churn tutorial](https://learn.microsoft.com/en-us/fabric/data-science/customer-churn). The file has one row per customer and an `Exited` field. Its original collection dates, sampling method, and bank identity are not documented, so I treat it as a teaching dataset rather than a representative sample of a named bank.

**Research question:** Is customer age associated with whether a customer exited the bank? My **hypothesis** is that exit is more common among older customers than younger customers. I will first compare observed exit proportions across age groups and then check whether the pattern persists after considering other available characteristics. This is an association question, not a claim that age causes exit.

## Personal codebook

| Field | Meaning and coding | Role |
|---|---|---|
| `Age` | Recorded customer age in years; create age bands 18–29, 30–39, 40–49, 50–59, and 60+ | Main explanatory variable |
| `Exited` | 1 = exited, 0 = retained | Response variable |
| `IsActiveMember` | 1 = marked active, 0 = marked inactive; the host gives no activity window | Additional explanatory variable |
| `NumOfProducts` | Number of recorded bank products, 1–4; combine 3 and 4 into a `Three or four` group for a stable frequency summary | Additional explanatory variable |

All four fields are present for all 10,000 rows. I will preserve any unexpected or missing values as missing instead of converting them to a valid category. I will not use `CustomerId`, surname, or row number as predictors.

## Brief literature review

I searched for **“retail banking customer churn age engagement products”** and **“bank customer churn prediction feature engineering”**. [Zhu (2024)](https://doi.org/10.54254/2754-1169/69/20230773) compared logistic regression and random forests in a bank churn study and reported that age was strongly associated with churn in that sample. [Brito et al. (2024)](https://doi.org/10.1186/s40854-023-00558-3) studied a much larger Brazilian bank dataset and found that behavioral features, including product and transaction measures, helped predict churn; they also emphasized careful data preparation and the problems caused by class imbalance. These studies support examining age alongside engagement and product information, but they do not establish that the same relationships hold in this teaching file.

*Preparation note: text and code were drafted with AI assistance and checked against the linked sources and dataset.*
