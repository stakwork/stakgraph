import axios from "axios";

// The verb is in the call's options.
export async function createWidget(widget: { name: string }) {
  return fetch(new Request("/widgets", { method: "POST", body: JSON.stringify(widget) }));
}

export async function renameWidget(id: string, name: string) {
  return fetch(`/widgets/${id}`, { method: "PUT", body: JSON.stringify({ name }) });
}

export async function removeWidget(id: string) {
  return axios({ url: `/widgets/${id}`, method: "delete" });
}

// A query string is not part of the route.
export async function pageOfWidgets(page: number) {
  return fetch(`/widgets?page=${page}`);
}

// axios.get with a config object has a route's shape: it is a request, not an endpoint.
export async function searchWidgets(params: Record<string, string>) {
  return axios.get("/widgets", { params });
}
