const result = sessionStorage.getItem("lastPrediction");
const labels = {
  Normal: ["💚", "Normal"],
  Abnormal_Heartbeat: ["⚠️", "Abnormal Heartbeat"],
  History_of_MI: ["🕰️", "History of Myocardial Infarction"],
  Myocardial_Infarction: ["🚨", "Myocardial Infarction"]
};
const [icon, label] = labels[result] || ["🫀", "No result available"];
document.querySelector("#result-icon").textContent = icon;
document.querySelector("#result-name").textContent = label;
