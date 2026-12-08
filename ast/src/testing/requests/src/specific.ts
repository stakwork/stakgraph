import axios from "axios";

const api = axios.create({ baseURL: "/" });

// A router picks the literal route: this is GET /widgets/featured, not also
// GET /widgets/:id.
export async function featuredWidgets() {
  return api.get("/widgets/featured");
}
