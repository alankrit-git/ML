const form = document.getElementById("predict-form");
const resultEl = document.getElementById("result");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const formData = new FormData(form);
  const payload = {
    age: Number(formData.get("age")),
    sex: Number(formData.get("sex")),
    chestPainType: Number(formData.get("chestPainType")),
    restingBloodPressure: Number(formData.get("restingBloodPressure")),
    cholesterol: Number(formData.get("cholesterol")),
    fastingBloodSugar: Number(formData.get("fastingBloodSugar")),
    restingEcg: Number(formData.get("restingEcg")),
    maxHeartRate: Number(formData.get("maxHeartRate")),
    exerciseInducedAngina: Number(formData.get("exerciseInducedAngina")),
    oldpeak: Number(formData.get("oldpeak")),
    stSlope: Number(formData.get("stSlope")),
    majorVesselsCount: Number(formData.get("majorVesselsCount")),
    thalassemia: Number(formData.get("thalassemia")),
  };

  const submitButton = form.querySelector("button[type=submit]");
  submitButton.disabled = true;
  submitButton.textContent = "Predicting…";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();

    if (!response.ok) {
      showError(data.error ?? "Something went wrong.");
      return;
    }

    showResult(data);
  } catch (err) {
    showError("Could not reach the prediction service. Please try again.");
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Predict Risk";
  }
});

function showResult(data) {
  const riskClass = `risk-${data.riskLevel.toLowerCase()}`;
  const probabilityPct = (data.probability * 100).toFixed(1);
  const verdict = data.hasHeartDisease
    ? "The model predicts an elevated likelihood of heart disease."
    : "The model predicts a low likelihood of heart disease.";

  resultEl.innerHTML = `
    <h2>Prediction Result</h2>
    <p><span class="risk-badge ${riskClass}">${data.riskLevel} risk</span></p>
    <p>${verdict}</p>
    <p>Estimated probability: <strong>${probabilityPct}%</strong></p>
    <p class="muted">This is a statistical estimate from a model trained on historical data,
    not a medical diagnosis.</p>
  `;
  resultEl.classList.remove("hidden");
}

function showError(message) {
  resultEl.innerHTML = `<p class="error">${message}</p>`;
  resultEl.classList.remove("hidden");
}
