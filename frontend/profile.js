document.addEventListener("DOMContentLoaded", async () => {
  try {
    const [{ user }, { items }] = await Promise.all([api("/api/auth/me"), api("/api/predictions")]);
    document.querySelector("#account-details").innerHTML = `<p><strong>${escapeHtml(user.name)}</strong></p><p>${escapeHtml(user.email)}</p>`;
    const list = document.querySelector("#history-list");
    list.innerHTML = items.length ? items.map(item => `<li><strong>${escapeHtml(item.original_filename)}</strong> — ${escapeHtml(item.result.replaceAll("_", " "))} <small>${escapeHtml(item.created_at)}</small></li>`).join("") : "<li>No ECG uploads yet.</li>";
  } catch { location.href = "/"; return; }
  document.querySelector("#signout").addEventListener("click", async () => { try { await api("/api/auth/logout", { method: "POST" }); location.href = "/"; } catch (error) { showError(error.message); } });
});

function escapeHtml(value) {
  const node = document.createElement("span"); node.textContent = value; return node.innerHTML;
}
