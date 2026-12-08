"""_NgramIndex.match == _ngram_match(prompt + output) on growing random histories (pure Python: no torch, no GPU)."""
import ast, random, sys
from pathlib import Path

src = Path(__file__).resolve().parents[1] / "hibana" / "engine" / "spec.py"
tree = ast.parse(src.read_text())
ns = {}
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in ("_ngram_match", "_NgramIndex"):
        exec(compile(ast.Module([node], []), str(src), "exec"), ns)
match, Index = ns["_ngram_match"], ns["_NgramIndex"]

rng = random.Random(0)
checks = hits = 0
for trial in range(3000):
    n = rng.choice([3, 4, 6, 6, 6, 8])
    max_len = rng.choice([5, 12, 15])
    vocab = rng.choice([2, 3, 5, 20])
    prompt = [rng.randrange(vocab) for _ in range(rng.randrange(0, 60))]
    if trial % 3 == 0 and prompt:  # repeated blocks: long matches and early exits
        prompt = (prompt * 4)[: rng.randrange(1, 200)]
    output = []
    idx = Index(prompt, n)
    for step in range(rng.randrange(1, 40)):
        k = rng.randrange(1, 9)
        if rng.random() < 0.5 and len(prompt + output) > 10:  # copy a span: n-gram hits
            h = prompt + output
            a = rng.randrange(0, len(h) - 5)
            output.extend(h[a:a + k])
        else:
            output.extend(rng.randrange(vocab) for _ in range(k))
        if not idx.sync(prompt, output):
            idx = Index(prompt, n)
            assert idx.sync(prompt, output)
        want = match(prompt + output, n, max_len)
        got = idx.match(max_len)
        checks += 1
        hits += want is not None
        if want != got:
            print("MISMATCH", trial, step, n, max_len, want, got)
            sys.exit(1)
    # the history changed other than by appending: sync must refuse
    output[-1] = output[-1] + 1
    assert not idx.sync(prompt, output)
print(f"PASS {checks} checks, {hits} with a match")
