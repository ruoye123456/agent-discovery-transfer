"""Check data invariants, rank accounting, and the zero-coverage prediction."""

from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from agentselect.retrieval.experiment import first, rank, transfer, rows, split

assert first("User: Hello   World!\nBegin!\nAI: output") == "hello world!"
np.testing.assert_array_equal(rank(np.array([[1, 1, 0], [0, 1, 0]]), np.array([1, 2])), [2, 11])
b = csr_matrix([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
for gamma in [0, 1]:
    g = transfer(b, gamma).toarray()
    assert np.allclose(g, g.T) and np.all(g.diagonal() == 0)
    assert g[0, 2] == 0
assert np.isclose(transfer(b, 0)[0, 1], 0.5)
queries = {r["query_id"]: first(r["query"]) for r in rows("PartII/queries")}
labels = {r["query_id"]: r["agent_ids"] for r in rows("PartII/rankings")}
assert all(len(l) == 1 for l in labels.values())
assert len(queries.keys() - labels.keys()) == 4
agents = {r["agent_id"]: set(r["tools"]) for r in rows("PartII/agents")}
assert len(set(map(frozenset, agents.values()))) == len(agents) == 34230
assert len(set.union(*agents.values())) == 12099
for salt in ("", "replication"):
    folder = Path("agentselect/results") / salt
    test = np.load(folder / "ranks.npz")
    assigned = {i: split(salt + queries[i]) for i in labels}
    train = {labels[i][0] for i, k in assigned.items() if k < 8}
    tools = set.union(*(agents[a] for a in train))
    assert set(test["ids"]) == {i for i, k in assigned.items() if k == 9}
    targets = [labels[i][0] for i in test["ids"]]
    np.testing.assert_array_equal(test["seen"], [a in train for a in targets])
    np.testing.assert_allclose(
        test["coverage"], [len(agents[a] & tools) / len(agents[a]) for a in targets]
    )
    assert np.all(test["History"][~test["seen"]] == 11)
    zero = test["coverage"] == 0
    for k in ["Overlap", "Discount"]:
        assert np.all(test[k + "Fixed"][zero] >= test["Direct"][zero])
        assert np.all(test[k + "Only"][zero] == 11)
    print(
        folder,
        "checks passed. Distinct test requests and targets:",
        len(set(queries[i] for i in test["ids"])),
        len(set(targets)),
    )

from agentselect.retrieval.local import decompose
from sklearn.preprocessing import normalize

z = normalize(csr_matrix([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]))
neighbors = np.array([[0, 1], [1, 0]])
sim = np.array([[1.0, 0.0], [1.0, 0.0]])
marginal, ridge = decompose(z, neighbors, sim)
for i in range(2):
    design = z[neighbors[i]].toarray()
    exact = np.linalg.solve(design.T @ design + 0.25 * np.eye(3), design.T @ sim[i])
    np.testing.assert_allclose(ridge[i], exact, atol=1e-6)
assert ridge[0, 1] > ridge[0, 0] > 0 > ridge[0, 2]
for tag, n in [
    ("source", 7439),
    ("replicationsource", 7678),
    ("blocked", 15500),
    ("confirmblocked", 14724),
    ("mule", 1018),
]:
    d = dict(np.load("agentselect/results/" + tag + ".npz"))
    assert len(d["ids"]) == n
    if tag.endswith("blocked"):
        assert not d["seen"].any()
    if tag == "mule":
        assert d["edited"].sum() == 95 and d["PoolHit"].all()
        np.testing.assert_array_equal(d["AdaptRidge"], d["AdaptPooled"])
    for method in ["Ridge", "AdaptRidge", "AdaptPooled", "Marginal", "Pooled", "Joint", "Odds"]:
        assert (d[method] >= 1).all()
        np.testing.assert_array_equal(d[method] <= 64, d["PoolHit"])
    print("Verified", tag)
