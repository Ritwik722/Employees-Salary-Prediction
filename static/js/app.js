const form = document.getElementById("predict-form");
const button = document.getElementById("submit-btn");
const result = document.getElementById("result");
const errorBox = document.getElementById("error");
const statusEl = document.getElementById("status");

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (response.ok) {
      statusEl.textContent = "MODEL READY";
    } else {
      statusEl.textContent = "DATASET REQUIRED";
      showError(data.message || "Add your training CSV and restart the application.");
    }
  } catch {
    statusEl.textContent = "API UNAVAILABLE";
  }
}
function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  result.classList.add("hidden");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.classList.add("hidden");
  result.classList.add("hidden");
  button.disabled = true;
  button.textContent = "Calculating…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        Age: document.getElementById("age").value,
        Hire_Year: document.getElementById("hire-year").value
      })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.details || data.error || "Prediction request failed.");
    const amount = new Intl.NumberFormat("en-IN", {maximumFractionDigits: 2}).format(data.predicted_salary);
    document.getElementById("salary").textContent = amount;
    document.getElementById("result-note").textContent = "Estimated value in the same currency/unit used by your Salary column.";
    result.classList.remove("hidden");
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Predict salary <span>→</span>';
  }
});
checkHealth();
