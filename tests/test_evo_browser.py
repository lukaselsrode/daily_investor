"""Fixture-only evidence: real journal, read-only observer and embedded JS. No simulation."""

import json
import re
import shutil
import socket
import subprocess
from types import SimpleNamespace

import pytest

from research.evolution import archive, visual
from research.v4_base import token
from research.v4_store import Journal, events, project

_NAME = "Scout </script><script>bad()</script>"
_SEED = -(2**60 + 1)


def _birth(short_id, x, parents=(), born=0, **extra):
    genes = {"cap": x, "flag": True, "threshold": None}
    return dict(
        id=short_id,
        slot=0,
        genes=genes,
        configId=token(genes),
        born=born,
        parents=list(parents),
        origin=ord(short_id[0]) - ord("A"),
        changes=[],
        status="complete",
        pattern=token(x),
        tradePattern=token(x),
        bp=x,
        sharpe=x,
        calmar=-x,
        portfolio=x / 100,
        **extra,
    )


def _journal(path):
    manifest = dict(kind="training", limit=19, forecast={"slots": 5}, private="not-for-browser")
    (path / "manifest.json").write_text(json.dumps(manifest))
    j = Journal(path, manifest)
    try:
        j.emit("status", status="running")
        starts = [
            _birth("A01", 1, source="manual", name=_NAME),
            _birth("B01", 2, source="incumbent"),
            _birth("C01", 3, ["A01"], source="variant", variantOf="original"),
            _birth("D01", 4, source="archive", sourceUid="old/F/1/C01"),
        ]
        run = dict(
            arm="F",
            seed=_SEED,
            runId="fixture",
            experiment=1,
            candidates={c["id"]: c for c in starts},
            roles=["Mixed"] * 4,
            founders=[
                dict(c, key="original" if not i else str(i), file="private-path")
                for i, c in enumerate(starts)
            ],
            frames=[],
        )
        j.emit("run", run, payload=run)
        j.finished = 4
        j.emit(
            "frame",
            run,
            frame=dict(
                generation=0, phase="initial", members=[[c["id"]] for c in starts], frontier=["A01"]
            ),
        )
        child = _birth(
            "D10003",
            5,
            ["D01", "A01"],
            born=1,
            inheritance={"cap": "A01"},
            mutation={"effective": ["cap"], "attempted": ["cap"], "steps": {"cap": 4}},
        )
        j.emit("births", run, 1, children=[child | {"status": "queued"}])
        j.finished = 5
        j.emit(
            "progress",
            run,
            1,
            id=child["id"],
            result={"bp": 5, "heldRuns": ["do-not-export"]},
            status="cached",
        )
        j.emit(
            "frame",
            run,
            1,
            frame=dict(
                generation=1,
                phase="selected",
                members=[["A01"], ["B01"], ["C01"], [child["id"]]],
                frontier=[child["id"]],
            ),
        )
        j.emit("status", status="completed")
    finally:
        j.close()


def _embedded(file):
    page = file.read_text()
    assert "connect-src 'none'" in page
    assert "__BUNDLE__" not in page and "__TREE_JS__" not in page
    assert _NAME not in page and "bad()" in page
    return json.loads(re.search(r'id="recorded">(.*?)</script>', page).group(1))


def _request(handler, route, headers="Host: 127.0.0.1:1234"):
    # Exercise the HTTP handler over a local socket pair, without network I/O.
    client, server = socket.socketpair()
    with client, server:
        client.sendall(f"GET {route} HTTP/1.0\r\n{headers}\r\n\r\n".encode())
        handler(server, ("127.0.0.1", 1234), SimpleNamespace(server_port=1234))
        server.shutdown(socket.SHUT_WR)
        return client.makefile("rb").read().split(b"\r\n\r\n", 1)


def test_observer_incremental_replay_and_privacy(tmp_path):
    _journal(tmp_path)
    before = events(tmp_path)
    page = visual.replay(tmp_path)
    assert page == tmp_path / "replay.html"
    data = _embedded(page)
    assert data["plan"]["slots"] == 5 and data["plan"]["limit"] == 19
    assert data["runs"][0]["seed"] == str(_SEED)
    assert data["runs"][0]["frames"] == project(events(tmp_path))["runs"][0]["frames"]
    handler = visual._handler(tmp_path)
    head, raw = _request(handler, "/events?after=3")
    assert b"200 OK" in head and b"no-store" in head
    delta = json.loads(raw)
    assert [e["seq"] for e in delta["events"]] == [4, 5, 6, 7]
    assert json.loads(_request(handler, "/events?after=7")[1])["events"] == []
    for body in (page.read_bytes(), _request(handler, "/events")[1]):
        assert not any(s in body for s in (b"private-path", b"not-for-browser", b"do-not-export"))
    assert b"403" in _request(handler, "/events", "Host: other")[0]
    assert (
        b"403" in _request(handler, "/events", "Host: 127.0.0.1:1234\r\nOrigin: https://other")[0]
    )
    assert b"400" in _request(handler, "/events?after=-1")[0]
    assert b"404" in _request(handler, "/manifest.json")[0]
    assert before == events(tmp_path)
    with pytest.raises(ValueError):
        visual.serve(tmp_path, 65536)
    with pytest.raises(ValueError):
        visual.replay(tmp_path / "missing")


def _archive(home):
    source = None
    for i, name in enumerate(("one", "two", "three")):
        start = _birth(
            "A01", 1, sourceUid=source, source="archive" if source else "manual", name=_NAME
        )
        other = _birth("B01", 2, source="random")
        child = _birth("A02", 1, ["B01", "A01"], 1, inheritance={"cap": "A01"})
        run = dict(
            arm="F",
            seed=42,
            candidates={c["id"]: c for c in [start, other, child]},
            frames=[
                dict(generation=0, members=[["A01"], ["B01"]]),
                dict(
                    generation=1,
                    members=[["A02"], ["A02"]],
                    frontier=["A02"],
                    moves=[dict(id="A02", status="accepted", **{"from": 0, "to": 1})],
                ),
            ],
        )
        manifest = dict(id=name, context={"digest": token(i)}, options={})
        results = {
            c["configId"]: dict(portfolio=c["portfolio"], heldRuns=[]) for c in (start, other)
        }
        archive.ingest(home, manifest, dict(campaign=name, runs=[run]), results)
        source = f"{name}/F/42/A02"


def test_archive_family_across_campaigns(tmp_path):
    _archive(tmp_path)
    before = (tmp_path / "archive.sqlite").read_bytes()
    graph = _embedded(visual.tree(tmp_path, "one/F/42/A01"))
    assert len(graph["nodes"]) == 9 and len(graph["edges"]) == 8
    assert len({n["uid"] for n in graph["nodes"]}) == 9
    assert len({n["genome"] for n in graph["nodes"]}) == 2
    assert {e["source"] for e in graph["edges"] if e["kind"] == "import"} == {
        "one/F/42/A02",
        "two/F/42/A02",
    }
    assert (tmp_path / "archive.sqlite").read_bytes() == before
    with pytest.raises(ValueError):
        visual.tree(tmp_path, "unknown")


def _node(script, payload):
    if not shutil.which("node"):
        pytest.skip("Node.js needed to execute embedded browser scripts")
    subprocess.run(
        ["node", "-e", script], input=json.dumps(payload), text=True, check=True, timeout=20
    )


def test_family_filters_and_retained_alleles(tmp_path):
    _archive(tmp_path)
    data = _embedded(visual.tree(tmp_path, "one/F/42/A01"))
    _node(
        r"""
const assert=require('node:assert/strict'), v=require('./scripts/v5_tree.js');
const data=JSON.parse(require('fs').readFileSync(0,'utf8')),g=v.buildGraph(data),focus=data.focus;
const tail=g.nodes.get('three/F/42/A02'),keys=g.order;
assert.equal(v.links(g,keys,true).length,5);
assert.equal(v.links(g,keys,false).length,8);
assert.equal(tail.incoming[0].source,'three/F/42/B01');
assert.equal(v.family(g,focus,'descendants').size,6);
assert.equal(v.family(g,tail.uid,'ancestors').size,9);
assert.equal(v.provenance(g,tail,'cap'),focus);
assert.equal(v.provenance(g,tail,'flag'),'unrecorded');
assert.equal(v.provenance(g,tail,'threshold'),'inactive');
assert.equal(v.difference(tail,g.nodes.get(focus)),null);
assert.equal(v.difference(tail,g.nodes.get('three/F/42/B01')).bp,-1);
assert.deepEqual(v.visible(g,focus,{mode:'all',campaign:'three',founder:focus,island:'B',generation:'1',survival:'surviving'}),[tail.uid]);
assert.equal(v.visible(g,focus,{mode:'descendants',survival:'pareto'}).length,3);
tail.mutation={effective:['cap']}; assert.match(v.provenance(g,tail,'cap'),/edited/);
assert.throws(()=>v.buildGraph({...data,edges:[...data.edges,{source:tail.uid,target:focus,kind:'parent'}]}),/Cycle/);
""",
        data,
    )


# Minimal DOM adapter for Node. Executes the actual embedded controllers, not
# a second implementation of the ledger, graph, or playback state machine.
_DOM = r"""
const assert=require('node:assert/strict'), input=JSON.parse(require('fs').readFileSync(0,'utf8'));
const html=input.html;
class Element {
  constructor(tag) {
    this.tag=tag; this.dataset={}; this.attrs={}; this.childNodes=[];
    this.style={setProperty(){}}; this.classList={toggle(){}}; this.value='';
  }
  append(...xs){ for(const x of xs){if(x instanceof Element)x.parentNode=this;this.childNodes.push(x)} }
  replaceChildren(...xs){this.childNodes=[]; this.append(...xs)}
  prepend(x){this.childNodes.unshift(x)}
  before(){} addEventListener(){} contains(){return false}
  setAttribute(k,v){this.attrs[k]=v}
  getAttribute(k){return this.attrs[k]}
  querySelectorAll(q){return q==='[data-tab]'?this.childNodes:[]}
  set textContent(x){this.replaceChildren(String(x))}
  get textContent(){return this.childNodes.map(x=>x?.textContent??x).join(' ')}
}
const elements={}, el=id=>elements[id];
for(const m of html.matchAll(/<\w+ [^>]*?id="([\w-]+)"/g)) elements[m[1]]=new Element(m[1]);
const main=new Element('main'); main.append(el('tree'),el('inspect'));
if(el('tabs'))for(const m of html.matchAll(/<button data-tab="(\w+)"/g)){
  const b=new Element('button'); b.dataset.tab=m[1]; el('tabs').append(b);
}
el('recorded').textContent=html.match(/id="recorded">(.*?)<\/script>/)[1];
global.document={getElementById:el,createElement:t=>new Element(t),createElementNS:(_,t)=>new Element(t),body:main};
global.window=global; global.Option=Element; global.location={hash:''}; global.history={replaceState(){}};
global.addEventListener=()=>{}; global.matchMedia=()=>({matches:false});
let nextPoll;
global.setTimeout=(fn,ms)=>{if(ms===450)nextPoll=fn};
global.fetch=async url=>{
  assert.ok(input.batches?.length,'unexpected request');
  const batch=input.batches.shift();assert.equal(url,'/events?after='+batch.after);
  return {ok:true,json:async()=>batch};
};
for(const m of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) new Function(m[1])();
"""


def test_embedded_replay_and_tree_controls(tmp_path):
    _journal(tmp_path)
    _archive(tmp_path)
    _node(
        _DOM
        + r"""
assert.equal(v5State().frame,0);
assert.equal(v5State().seed,'-1152921504606846977');
assert.equal(el('board').childNodes.length,4);
assert.ok(!el('board').textContent.includes('D10003'));
el('next').onclick();
assert.match(el('board').textContent,/D10003/);
for(const b of el('tabs').childNodes) b.onclick();
const tab=name=>el('tabs').childNodes.find(b=>b.dataset.tab===name).onclick();
tab('founders');assert.match(el('founders').textContent,/old\/F\/1\/C01/);
tab('metrics');assert.match(el('metrics').textContent,/D10003/);
tab('genetics');assert.match(el('genetics').textContent,/4.0000/);
tab('tree');assert.match(el('tree').textContent,/5 individuals/);
el('prev').onclick();assert.match(el('tree').textContent,/4 individuals/);
assert.ok(!el('tree').textContent.includes('D10003'));
""",
        {"html": visual.replay(tmp_path).read_text()},
    )
    _node(
        _DOM
        + r"""
assert.match(el('tree').textContent,/9 individuals/);
assert.match(el('tree').textContent,/5 recorded descendants/);
assert.match(el('inspect').textContent,/Surviving descendants in 3 campaign/);
const bar=main.childNodes.at(-1),select=bar.childNodes[0];
select.value='three/F/42/A01';select.onchange();
assert.match(el('inspect').textContent,/Historical import/);
assert.match(el('inspect').textContent,/No fitness or behavior delta/);
""",
        {"html": visual.tree(tmp_path, "one/F/42/A01").read_text()},
    )


def test_live_pause_rewind_and_catch_up(tmp_path):
    _journal(tmp_path)
    history = visual._history(tmp_path)
    batches = [
        history
        | dict(
            after=start, seq=end, events=history["events"][start:end], plan=visual._plan(tmp_path)
        )
        for start, end in [(0, 3), (3, 5), (5, 7)]
    ]
    _node(
        _DOM
        + r"""
setImmediate(async()=>{
  assert.equal(v5State().seq,3);assert.equal(v5State().live,true);
  assert.match(el('stats').textContent,/4 \/ 5/);assert.match(el('stats').textContent,/0 \/ 19/);
  el('play').onclick();assert.equal(v5State().live,false);
  await nextPoll();assert.equal(v5State().seq,5);
  assert.ok(!el('board').textContent.includes('D10003'));
  el('jump').onclick();assert.match(el('board').textContent,/D10003/);
  await nextPoll();assert.equal(v5State().seq,7);assert.equal(v5State().frame,1);
  el('prev').onclick();assert.equal(v5State().frame,0);
  assert.ok(!el('board').textContent.includes('D10003'));
  el('jump').onclick();assert.equal(v5State().frame,1);
  assert.match(el('status').textContent,/completed/);
});
""",
        {"html": visual._render("v5_view.html", None), "batches": batches},
    )
