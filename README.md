# Employee Burnout Prediction

A team project (6 people, Group 10) from 42048 Studio 3: Innovation at the University of Technology Sydney, 2026. We built machine learning models to help HR teams spot burnout early.

**My role: ML model development and tuning.** I built and compared the classifiers, ran the hyperparameter search with stratified cross-validation, and checked that the final models were stable across folds. I also co-wrote the modelling and results sections of the team's research paper.

**Tools:** Python, pandas, scikit-learn, Tableau

## The problem

Two questions about 150,000 technology employees:

- **Task A:** What is each employee's burnout level (Low, Moderate or High)?
- **Task B:** Will an at-risk employee seek professional help?

Together they let HR find people who are burning out and are unlikely to ask for support, so the business can reach out first.

## Approach

- Followed the CRISP-DM process.
- Capped outliers on four skewed columns with the IQR method.
- Engineered five features: total work hours, a mental health index, a stress-to-anxiety ratio, a support index and a lifestyle score.
- Removed `burnout_score` from the inputs, because the burnout level is derived from it and keeping it would leak the answer.
- Compared logistic regression, random forest and gradient boosting, all with balanced class weights because High burnout is very rare (65 of 150,000 rows).
- Tuned the models with GridSearchCV and 3-fold stratified cross-validation, then confirmed stability with 5-fold cross-validation.

## Results reported in the team paper

| Task | Best model | Accuracy | Weighted F1 | ROC-AUC |
| --- | --- | --- | --- | --- |
| A: burnout level | Random forest (tuned: 300 trees, depth 20) | 92.1% | 0.924 | 0.959 |
| B: seeks help | Gradient boosting (tuned) | 67.8% | 0.272 | 0.706 |

The strongest burnout drivers were stress level, the mental health index, depression score, total work hours and work-life balance. Help-seeking was much harder to predict from workplace data alone, so that model is better for prioritising outreach than for labelling individuals.

## This notebook

`notebooks/burnout_model_development.ipynb` rebuilds the modelling stage from scratch for this portfolio. Its random split differs slightly from the one in the paper, so the numbers are close but not identical (tuned random forest: 91.2% accuracy, 0.918 weighted F1).

![Task A results](figures/task_a_results.png)

## Data

The data is the public Kaggle file `tech_mental_health_burnout.csv` (150,000 rows, 25 columns). It is not stored here. Download it from Kaggle and save it as `data/tech_mental_health_burnout.csv` to run the notebook.

## Team

Tanisha Arora (business context and scope), Sanjana Jadam (stakeholders and success criteria), Shubham Doshi (data cleaning and preprocessing), Vaishnavi Dehane (EDA, hypothesis testing and Tableau dashboard), Harsh Wangikar (model development and tuning) and Kanishka Rai (model evaluation and recommendations).

## Author

Harsh Wangikar · [LinkedIn](https://linkedin.com/in/harshwangikar) · [Portfolio](https://harshwangikar.github.io)
