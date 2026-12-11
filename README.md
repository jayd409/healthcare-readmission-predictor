# Healthcare Readmission Predictor

Patients who bounce back to hospital soon after discharge are a cost and a warning sign. This model flags who is most at risk before they leave, so care teams can plan follow-up where it matters most.

**Live case study:** https://jayd409.github.io/projects/healthcare-readmission-predictor/

## Business question
Which patients are most likely to be readmitted within 30 days of discharge?

## Approach
- Uses age, sex, length of stay, prior admissions, comorbidities, primary diagnosis, discharge disposition and insurance type.
- Trains a logistic regression from scratch on 80% of patients and evaluates on the held-out 20%.
- Stores scored patients in SQLite and summarises readmission and risk by age band and risk tier.

## Key results
- 3,000 patients, of whom 43.9% were readmitted (a deliberately high-risk simulated cohort).
- Test AUC 0.683 with 63.0% accuracy, 51.3% sensitivity and 72.1% specificity.
- Readmission rises with age, from 39.3% for patients under 40 to 50.4% for those 70 and over.
- Patients flagged high-risk are readmitted at 59.3%, versus 35.6% for everyone else.

## Data
Simulated. Condition-level readmission rates start from CMS benchmarks and are raised by age, prior admissions and comorbidities, so the overall rate is well above the national average. Simulated with a fixed random seed, so every run produces identical results.

## How to run
Requires Python 3.9 or newer.

```bash
git clone https://github.com/jayd409/healthcare-readmission-predictor.git
cd healthcare-readmission-predictor
pip install -r requirements.txt
python main.py
```

Then open `outputs/dashboard.html` in a browser.

## Outputs
- `outputs/dashboard.html`
- `outputs/patient_predictions.csv`
- `outputs/data.db` (SQLite database)

## Project structure
```
.gitignore
main.py
requirements.txt
src/data_loader.py
src/database.py
src/ml_utils.py
src/model.py
src/utils.py
src/visualizer.py
```

## Tech stack
Python, pandas, NumPy, SQLite, Matplotlib, Seaborn

## Author
Jay Desai · [desai.p.jay@gmail.com](mailto:desai.p.jay@gmail.com) · [Portfolio](https://jayd409.github.io) · [GitHub](https://github.com/jayd409)
