// The router is mounted under /api where the parser cannot see it, so the
// test's /api/widgets/7 is the route /widgets/:id. Its source also holds
// "/widgets" as a substring, which is not a call to GET or POST /widgets.
describe("integration: widgets", () => {
  it("GET /api/widgets/7 returns one widget", async () => {
    const res = await fetch("http://localhost:3000/api/widgets/7");
    expect(res.status).toBe(200);
  });
});
