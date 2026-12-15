document.addEventListener("DOMContentLoaded", async () => {
  const accountLink = document.querySelector("#account-link");
  try {
    const { user } = await api("/api/auth/me");
    accountLink.textContent = `👤 ${user.name}`;
    accountLink.href = "profile.html";
  } catch { location.replace("/"); return; }

  document.querySelector("#upload-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = document.querySelector("#ecgFile").files[0];
    if (!file) return;
    try {
      const form = new FormData(); form.append("ecgFile", file);
      const result = await api("/api/predictions", { method: "POST", body: form });
      sessionStorage.setItem("lastPrediction", result.result);
      location.href = "result.html";
    } catch (error) {
      if (error.message === "Sign in to continue.") location.href = "/";
      else showError(error.message);
    }
  });
});
