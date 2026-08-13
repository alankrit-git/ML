# Heart Disease Risk Predictor

A small healthcare-themed web application that predicts the likelihood of
heart disease from patient vitals, built with **ASP.NET Core 8** and
**ML.NET**.

> ⚠️ **Not medical advice.** This is an educational demonstration of machine
> learning on the UCI Heart Disease dataset. It is not a diagnostic device
> and must never be used to make real medical decisions. Always consult a
> qualified healthcare professional.

## How it works

- `data/heart.csv` — the UCI Heart Disease (Cleveland) dataset: 303 patient
  records, 13 clinical features, and a binary target (presence of heart
  disease).
- On first run, `HeartDiseaseModelService` trains an ML.NET binary
  classifier (`SdcaLogisticRegression`) on the dataset — one-hot encoding
  the categorical features (chest pain type, resting ECG, ST slope,
  thalassemia), normalizing all features, evaluating on a held-out test
  split (accuracy/AUC/F1 logged to the console), and finally retraining on
  the full dataset. The trained model is cached to `models/HeartDiseaseModel.zip`
  so subsequent runs load instantly instead of retraining.
- `POST /api/predict` accepts a patient's vitals as JSON, validates them,
  and returns a prediction with probability and a Low/Moderate/High risk
  bucket.
- `wwwroot/index.html` is a plain HTML/JS form for entering vitals and
  viewing the prediction in the browser.

## Project layout

```
HeartDiseasePredictor.sln
src/HeartDiseasePredictor.Web/   # ASP.NET Core minimal API + static UI
data/heart.csv                  # training dataset
models/                         # trained model cache (generated, gitignored)
```

## Running it

Requires the [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0).

```bash
dotnet run --project src/HeartDiseasePredictor.Web
```

The console will print the model's evaluation metrics on first run, then the
app listens on the URL printed at startup (e.g. `http://localhost:5000`).
Open it in a browser to use the form, or call the API directly:

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 61, "sex": 1, "chestPainType": 3, "restingBloodPressure": 150,
    "cholesterol": 260, "fastingBloodSugar": 0, "restingEcg": 1,
    "maxHeartRate": 105, "exerciseInducedAngina": 1, "oldpeak": 3.2,
    "stSlope": 2, "majorVesselsCount": 2, "thalassemia": 3
  }'
```

## Dataset feature reference

| Field | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | 0 = female, 1 = male |
| `chestPainType` | 0 = typical angina, 1 = atypical angina, 2 = non-anginal pain, 3 = asymptomatic |
| `restingBloodPressure` | Resting blood pressure (mm Hg) |
| `cholesterol` | Serum cholesterol (mg/dl) |
| `fastingBloodSugar` | 1 if fasting blood sugar > 120 mg/dl, else 0 |
| `restingEcg` | 0 = normal, 1 = ST-T wave abnormality, 2 = left ventricular hypertrophy |
| `maxHeartRate` | Maximum heart rate achieved |
| `exerciseInducedAngina` | 1 = yes, 0 = no |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `stSlope` | 0 = upsloping, 1 = flat, 2 = downsloping |
| `majorVesselsCount` | Number of major vessels (0-4) colored by fluoroscopy |
| `thalassemia` | 0 = unrecorded, 1 = fixed defect, 2 = normal, 3 = reversible defect |

Source: [UCI Machine Learning Repository — Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).
