/**
 * Free External Pinger via Cloudflare Workers (100,000 requests/day free).
 *
 * Deploy with Wrangler:
 *   1. Put your Render URL in wrangler.toml (or PING_URLS secret/var).
 *   2. `npx wrangler deploy`
 */
export default {
  async scheduled(_event, env, _ctx) {
    const raw = env.PING_URLS || "https://your-roxy-app.onrender.com/ping";
    const urls = raw
      .split(",")
      .map((u) => u.trim())
      .filter(Boolean);

    await Promise.allSettled(
      urls.map(async (url) => {
        const res = await fetch(url, {
          method: "GET",
          headers: {
            "User-Agent": "RoxyCloudflarePinger/1.0",
            "Cache-Control": "no-cache",
          },
        });
        console.log(`${url} -> ${res.status}`);
      })
    );
  },

  async fetch(request, env, ctx) {
    await this.scheduled(null, env, ctx);
    return new Response("Roxy Cloudflare pinger active.\n", { status: 200 });
  },
};
