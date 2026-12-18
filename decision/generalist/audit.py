"""Check holdout identities and rendered profiles from the unmodified benchmark."""
from decision.generalist.data import clean,read
from decision.data import examples


def panels(samples):
    return {tuple(sorted(map(clean,p))) for r in samples for p in r['skills']}


def main():
    test=read('test')
    by_id={r['id']:r for r in test}
    for qid,y,state in examples('test-go'):
        r=by_id[qid]
        assert state=={'task':r['task'],'skills':r['skills'][y]}
    seen=set()
    for split in ('shared','blind','confirm'):
        ids={r['id'] for r in read(split)}
        assert ids <= by_id.keys() and not ids.intersection(seen)
        seen.update(ids)
    reference=panels(test+read('blind')+read('confirm'))
    for split in ('train','adapt','valid','valid-plain'):
        rows=read(split)
        assert not set(by_id).intersection(r['id'] for r in rows)
        assert not reference.intersection(panels(rows))
    print(len(seen),'unique comparison tasks, zero panel and task overlap with fitting splits')


if __name__=='__main__':
    main()
