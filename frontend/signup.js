document.querySelector("#signup-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try { await api("/api/auth/signup", { method: "POST", body: jsonBody(event.currentTarget) }); location.href = "/"; }
  catch (error) { showError(error.message); }
});
