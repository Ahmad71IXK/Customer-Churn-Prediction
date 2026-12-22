# Iranian Churn

Source: Iranian Churn (2020), UCI Machine Learning Repository.
[Dataset and definitions](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) · [DOI](https://doi.org/10.24432/C5JW3Z) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The original Customer Churn.csv is saved as customerChurn.csv without changing the contents. The code removes extra spaces in the column names. The first nine months describe the customer. Churn gives the outcome at the end of month 12. No customer ID appears in this CSV.

| Column | Meaning | How we use it |
|---|---|---|
| Call Failure | Number of failed calls | Input |
| Complains | 0 means no complaint, 1 means a complaint | Input |
| Subscription Length | Months on the service | Input |
| Charge Amount | Charge band. UCI says 0 to 9. Five training rows have 10. | Input, keep 0 to 10 |
| Seconds of Use | Total call time in seconds | Input |
| Frequency of use | Number of calls | Input |
| Frequency of SMS | Number of text messages | Input |
| Distinct Called Numbers | Count of different numbers called | Input |
| Age Group | 1 is the youngest group, 5 is the oldest | Input |
| Tariff Plan | 1 is pay as you go, 2 is a contract | Input |
| Status | 1 is active, 2 is inactive | Comparison only. It may be too close to the decision. |
| Age | Age value provided with the group | Comparison only. It repeats age information. |
| Customer Value | Value calculated by the company | Comparison only. UCI does not give a formula we can use for a new customer. |
| Churn | 0 stayed, 1 left | Target only |

The three excluded inputs are available in the source. We test their effect on validation data. We do not claim that Status comes from the future. We leave it out to make the form useful even if account status has not been updated.

Original file SHA-256: 90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1.
