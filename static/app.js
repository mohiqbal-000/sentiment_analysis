const reviewInput = document.querySelector("#review-text");
const charCount = document.querySelector("#char-count");
const analyzeButton = document.querySelector("#analyze-button");
const errorMessage = document.querySelector("#form-error");
const resultEmpty = document.querySelector("#result-empty");
const resultContent = document.querySelector("#result-content");
const resultLoading = document.querySelector("#result-loading");

const samples = {
  positive: "A beautifully made film with a thoughtful script and performances that stayed with me long after the credits. Every scene felt purposeful, and I would happily watch it again.",
  negative: "The plot was painfully predictable, the dialogue felt lifeless, and the characters made one baffling decision after another. I kept checking how much time was left.",
};

reviewInput.addEventListener("input", () => {
  charCount.textContent = `${reviewInput.value.length.toLocaleString()} / 10,000`;
  errorMessage.hidden = true;
});

document.querySelectorAll("[data-sample]").forEach((button) => {
  button.addEventListener("click", () => {
    reviewInput.value = samples[button.dataset.sample];
    reviewInput.dispatchEvent(new Event("input"));
    reviewInput.focus();
  });
});

analyzeButton.addEventListener("click", async () => {
  errorMessage.hidden = true;
  if (!reviewInput.value.trim()) {
    errorMessage.textContent = "Enter a review before analyzing it.";
    errorMessage.hidden = false;
    reviewInput.focus();
    return;
  }

  analyzeButton.disabled = true;
  resultEmpty.hidden = true;
  resultContent.hidden = true;
  resultLoading.hidden = false;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: reviewInput.value }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The review could not be analyzed.");
    showResult(result);
  } catch (error) {
    resultEmpty.hidden = false;
    errorMessage.textContent = error.message;
    errorMessage.hidden = false;
  } finally {
    resultLoading.hidden = true;
    analyzeButton.disabled = false;
  }
});

function showResult(result) {
  const negative = result.sentiment === "negative";
  const sentimentValue = document.querySelector("#sentiment-value");
  const symbol = document.querySelector("#sentiment-symbol");
  const confidenceValue = document.querySelector("#confidence-value");
  const confidenceLabel = document.querySelector("#confidence-label");
  const confidenceBar = document.querySelector("#confidence-bar");

  sentimentValue.textContent = negative ? "Negative" : "Positive";
  sentimentValue.classList.toggle("is-negative", negative);
  symbol.classList.toggle("is-negative", negative);
  confidenceLabel.textContent = (result.confidence_label || "Model score").toUpperCase();
  confidenceValue.textContent = result.confidence === null ? "N/A" : `${Math.round(result.confidence * 100)}%`;
  confidenceBar.style.width = result.confidence === null ? "0%" : `${Math.round(result.confidence * 100)}%`;
  confidenceBar.classList.toggle("is-negative", negative);
  document.querySelector("#result-model").textContent = result.model_name;
  resultContent.hidden = false;
}