 Institutional Credit Risk & Expected Loss Pricing Pipeline

An end-to-end quantitative risk management pipeline built in Python to evaluate institutional loan portfolios, segment credit profiles, and compute expected financial loss.

System Architecture & Features
* Data Processing: Cleans and parses historical credit data profiles.
* FICO Bucketing Engine: Utilizes quantile-based categorization (`pd.qcut`) to discretize continuous FICO credit scores into ordinally ranked risk tiers.
* Probability of Default (PD) Modeling: Trains a regularized Logistic Regression classifier to evaluate default probabilities based on user features.
* Expected Loss Module: Computes continuous Expected Loss (EL) vectors using the foundational financial risk formula:

$$EL = PD \times LGD \times EAD$$

Where LGD (Loss Given Default) is calculated via asset recovery rates, and EAD represents total exposure at default (loan amount).

 Tech Stack
* Python
* Pandas, NumPy
* Scikit-learn
