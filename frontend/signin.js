document.querySelector("#signin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await api("/api/auth/login", { method: "POST", body: jsonBody(event.currentTarget) });
    location.href = "dashboard.html";
  } catch (error) { showError(error.message); }
});

api("/api/auth/me").then(() => { location.href = "dashboard.html"; }).catch(() => {});
