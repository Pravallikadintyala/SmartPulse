let csrfToken = "";

async function api(path, options = {}) {
  if (!csrfToken && !["GET", "HEAD"].includes(options.method || "GET")) {
    csrfToken = (await api("/api/auth/csrf")).csrfToken;
  }
  const headers = new Headers(options.headers || {});
  if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
  if (csrfToken && !["GET", "HEAD"].includes(options.method || "GET")) headers.set("X-CSRFToken", csrfToken);
  const response = await fetch(path, { ...options, headers, credentials: "same-origin" });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function showError(message) {
  const target = document.querySelector("[data-message]");
  if (target) { target.textContent = message; target.hidden = false; }
}

function jsonBody(form) {
  return JSON.stringify(Object.fromEntries(new FormData(form)));
}
