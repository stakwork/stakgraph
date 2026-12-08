import axios from "axios";

const api = axios.create({ baseURL: "/" });

export async function loadWidget(id: string) {
  return api.get(`/widgets/${id}`);
}

export async function listAll() {
  return api.get("/widgets");
}

// axios is an HTTP client whatever the call's shape: this stays a request
// although it reads like `app.post("/widgets", handler)`.
export async function saveWidget(widget: { name: string }) {
  return axios.post("/widgets", widget);
}

export async function listWith(client: { get(path: string): Promise<unknown> }) {
  return client.get("/widgets");
}

// A path built from placeholders alone names no route.
export async function runOf(workflow: string, runId: string) {
  return fetch(`${workflow}/${runId}`);
}

// Lookups that read like requests and are not.
export function lookups(
  nameOf: Map<string, string>,
  searchParams: URLSearchParams,
  redisClient: { get(key: string): unknown },
  r: { url: string },
  e: { name: string },
) {
  const name = nameOf.get(`${r.url} ${e.name}`);
  const id = searchParams.get("id");
  const session = redisClient.get("session:1");
  return { name, id, session };
}
