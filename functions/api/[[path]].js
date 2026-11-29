/**
 * Cloudflare Pages Function — Same-origin reverse proxy for /api/*
 *
 * Forwards requests from https://warmword.pages.dev/api/* to the Kotlin/Spring Boot
 * backend configured in env.WARMWORD_BACKEND_ORIGIN (e.g. https://warmword-api.onrender.com),
 * keeping cookies (ww_guest, ww_session) first-party on warmword.pages.dev and preserving
 * strict CSP (connect-src 'self').
 */
export async function onRequest(context) {
  const { request, env } = context;
  const backendOrigin = (env.WARMWORD_BACKEND_ORIGIN || "").trim().replace(/\/+$/, "");
  if (!backendOrigin) {
    return new Response(
      JSON.stringify({
        code: "BACKEND_NOT_CONFIGURED",
        message: "WARMWORD_BACKEND_ORIGIN is not configured on Cloudflare Pages.",
      }),
      {
        status: 503,
        headers: { "Content-Type": "application/json; charset=utf-8" },
      }
    );
  }

  const incomingUrl = new URL(request.url);
  const targetUrl = `${backendOrigin}${incomingUrl.pathname}${incomingUrl.search}`;

  const upstreamHeaders = new Headers();
  const forwardHeaderNames = [
    "accept",
    "accept-language",
    "content-type",
    "cookie",
    "user-agent",
  ];
  for (const name of forwardHeaderNames) {
    const val = request.headers.get(name);
    if (val) upstreamHeaders.set(name, val);
  }

  const clientIp = request.headers.get("cf-connecting-ip");
  if (clientIp) {
    upstreamHeaders.set("x-forwarded-for", clientIp);
  }
  // Optional shared secret (set the SAME value as WARMWORD_PROXY_SECRET on Cloudflare Pages
  // and on Render). The backend then rejects direct calls to its onrender.com URL and
  // rate-limits by the real player IP below instead of Cloudflare's shared Worker IP.
  const proxySecret = (env.WARMWORD_PROXY_SECRET || "").trim();
  if (proxySecret) {
    upstreamHeaders.set("x-warmword-proxy", proxySecret);
    if (clientIp) upstreamHeaders.set("x-warmword-client-ip", clientIp);
  }
  upstreamHeaders.set("x-forwarded-host", incomingUrl.host);
  upstreamHeaders.set("x-forwarded-proto", "https");

  const method = request.method.toUpperCase();
  const hasBody = method !== "GET" && method !== "HEAD";

  try {
    const upstreamResp = await fetch(targetUrl, {
      method,
      headers: upstreamHeaders,
      body: hasBody ? request.body : undefined,
      redirect: "manual",
    });

    const respHeaders = new Headers();
    for (const [k, v] of upstreamResp.headers.entries()) {
      if (k.toLowerCase() !== "set-cookie") {
        respHeaders.set(k, v);
      }
    }
    const cookies =
      typeof upstreamResp.headers.getSetCookie === "function"
        ? upstreamResp.headers.getSetCookie()
        : [];
    if (cookies.length > 0) {
      for (const c of cookies) {
        respHeaders.append("Set-Cookie", c.replace(/;\s*SameSite=None/gi, "; SameSite=Lax"));
      }
    } else {
      const singleCookie = upstreamResp.headers.get("set-cookie");
      if (singleCookie) {
        respHeaders.append(
          "Set-Cookie",
          singleCookie.replace(/;\s*SameSite=None/gi, "; SameSite=Lax")
        );
      }
    }
    respHeaders.set("Cache-Control", "no-store");

    return new Response(upstreamResp.body, {
      status: upstreamResp.status,
      statusText: upstreamResp.statusText,
      headers: respHeaders,
    });
  } catch (err) {
    return new Response(
      JSON.stringify({
        code: "UPSTREAM_UNAVAILABLE",
        message: "Warmword backend is waking up — please retry in a few seconds.",
      }),
      {
        status: 503,
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
        },
      }
    );
  }
}
