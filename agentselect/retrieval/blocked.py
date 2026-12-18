"""Independent profile holdout with exact request-group purging."""

import numpy as np
from agentselect.retrieval.local import CACHE, generate
from agentselect.retrieval.experiment import rows, data, split, SALT

docs, b, ids, texts, y, f = data()
reserved = np.array([split("blocked/" + a["agent_id"]) < 2 for a in rows("PartII/agents")])
test = reserved[y]
test_text = set(texts[test])
removed = np.array([t in test_text for t in texts]) & ~test
history = ~test & ~removed & (f < 9)
cal = ~test & ~removed & (f == 9)
ev = test | cal
print("history/calibration/test/purged", history.sum(), cal.sum(), test.sum(), removed.sum())
assert not set(y[test]) & set(y[cal | history])
assert not set(texts[test]) & set(texts[cal | history])
cand, x = generate(docs, b, texts[history], y[history], texts[ev])
np.savez(
    CACHE / (SALT + "blocked.npz"),
    cand=cand,
    x=x,
    y=y[ev],
    ids=ids[ev],
    f=np.where(test[ev], 9, 8),
    seen=np.isin(y[ev], y[history]),
)
