import { Hono } from "hono";

// Route definitions have the shape of requests. `api` is also a common name
// for an HTTP client (see client.ts), so only the endpoint finders can tell
// that these are routes.
export function mountRoutes(app: Hono, api: Hono) {
  app.get("/widgets", listWidgets);
  api.get("/widgets/:id", getWidget);
  api.post("/widgets", (c) => c.json({ ok: true }));
  app.put("/widgets/:id", (c) => c.json({ ok: true }));
  app.delete("/widgets/:id", (c) => c.json({ ok: true }));
  app.get("/widgets/featured", (c) => c.json([]));
}

export function listWidgets(c) {
  return c.json([]);
}

export function getWidget(c) {
  return c.json({ id: c.req.param("id") });
}
