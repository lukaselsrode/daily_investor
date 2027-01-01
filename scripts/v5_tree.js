// V5: one graph model for a recorded run at the cursor and an archive family.
;(() => {
  'use strict';
  const letter = i => Number.isInteger(i) ? String.fromCharCode(65 + i) : '?';
  const label = n => n.name && n.name !== n.id ? `${n.uid} · ${n.name}` : n.uid;
  const unique = a => [...new Set(a)];
  const status = n => n.pending ? 'pending' : n.survivor === true ? 'surviving' :
    n.survivor === false ? 'removed' : 'unknown';
  const islands = n => unique([n.origin, ...(n.islands || []), ...(n.membership || []).map(m => m.island)]).filter(Number.isInteger);
  const moved = n => (n.moves || []).filter(m => m.id === n.id && m.status === 'accepted');

  // A run is already cut at the cursor by the replay controller. Never turn
  // a migrant copy, a repeated configuration or a cache hit into a birth.
  function runData(run) {
    const frame = run.frames.at(-1), last = frame?.generation ?? -1;
    const founders = new Map((run.founders || []).map(f => [f.id, f]));
    const nodes = Object.values(run.candidates).map(c => ({
      ...founders.get(c.id), ...c, uid:c.id, arm:run.arm, seed:run.seed,
      pending:c.born > last, survivor:frame?.members.some(a => a.includes(c.id)),
      pareto:frame?.frontier?.includes(c.id), moves:[], islands:[], membership:[],
    }));
    const index = new Map(nodes.map(n => [n.uid,n]));
    for (const f of run.frames) {
      f.members.forEach((group,i) => {
        for (const id of group) {
          const n = index.get(id);
          if (!n) continue;
          n.membership.push({island:i,generation:f.generation,phase:f.phase});
          if (f === frame) n.islands.push(i);
        }
      });
      for (const m of f.moves || []) index.get(m.id)?.moves.push({...m,generation:f.generation});
    }
    const edges = nodes.flatMap(n => n.parents.map(source => ({source,target:n.uid,kind:n.variantOf?'variant':'parent'})));
    return {nodes,edges};
  }

  function buildGraph(data) {
    const nodes = new Map();
    for (const row of data.nodes) {
      if (nodes.has(row.uid)) throw Error('Duplicate individual');
      nodes.set(row.uid, {...row, incoming:[], children:[], level:0, represented:row.survivor === true && !row.pending});
    }
    for (const e of data.edges) {
      const a = nodes.get(e.source), b = nodes.get(e.target);
      if (!a || !b || !['parent','variant','import'].includes(e.kind)) throw Error('Invalid ancestry edge');
      a.children.push(e.target);
      b.incoming.push(e);
    }
    // SQLite edge order is not mating order. Use recorded parent order for
    // both primary projection and the first-parent behavior comparison.
    const order = [], degree = new Map();
    for (const [key,n] of nodes) {
      n.incoming.sort((a,b) => (n.parents || []).indexOf(a.source) - (n.parents || []).indexOf(b.source));
      degree.set(key,n.incoming.length);
      if (!n.incoming.length) order.push(key);
    }
    // Topological depth (not generation) also works for G0 variants and for
    // campaigns restarting their local generation counters after an import.
    for (const key of order) {
      const n = nodes.get(key);
      for (const id of n.children) {
        const child = nodes.get(id);
        child.level = Math.max(child.level, n.level+1);
        degree.set(id,degree.get(id)-1);
        if (!degree.get(id)) order.push(id);
      }
    }
    if (order.length !== nodes.size) throw Error('Cycle in ancestry');
    for (let k=order.length-1; k>=0; k--) {
      const n = nodes.get(order[k]);
      if (n.represented) for (const edge of n.incoming) nodes.get(edge.source).represented = true;
    }
    return {nodes,order};
  }

  function family(graph,id,direction) {
    const keys = new Set();
    if (graph.nodes.has(id)) keys.add(id);
    for (const key of keys) {
      const n = graph.nodes.get(key);
      if (direction === 'ancestors') for (const e of n.incoming) keys.add(e.source);
      else for (const child of n.children) keys.add(child);
    }
    return keys;
  }

  function visible(graph,selected,view) {
    const focus = graph.nodes.get(selected);
    const allowed = view.mode === 'all' ? null : view.mode === 'focus' ?
      new Set([selected,...focus.children,...focus.incoming.map(e=>e.source)]) : family(graph,selected,view.mode);
    const line = view.founder ? family(graph,view.founder,'descendants') : null;
    return graph.order.filter(key => {
      const n = graph.nodes.get(key);
      return (!allowed || allowed.has(key)) && (!line || line.has(key)) &&
        (!view.campaign || view.campaign === n.campaign) && (!view.generation || String(n.born) === view.generation) &&
        (!view.island || islands(n).map(letter).includes(view.island)) &&
        (!view.survival || view.survival === status(n) || (view.survival === 'pareto' && n.pareto) ||
          (view.survival === 'extinct' && status(n) === 'removed' && !n.represented));
    });
  }

  function links(graph,keys,primary) {
    const shown = new Set(keys);
    return keys.flatMap(id => {
      const incoming = graph.nodes.get(id).incoming;
      return (primary ? incoming.slice(0,1) : incoming).filter(e => shown.has(e.source));
    });
  }

  // Trace only logged sources, never guess from matching values. Inactive
  // fields and effectively mutated fields cannot carry through an old allele.
  function provenance(graph,n,k) {
    if (n.genes[k] == null) return 'inactive';
    while (n.incoming.length) {
      if (n.mutation?.effective?.includes(k)) return `edited at ${n.uid}`;
      const source = n.inheritance?.[k];
      const edge = n.incoming.find(e => e.kind === 'import' || e.source === source || graph.nodes.get(e.source).id === source);
      if (!edge) return source === 'default' ? `default at ${n.uid}` : 'unrecorded';
      const parent = graph.nodes.get(edge.source);
      if (parent.genes?.[k] !== n.genes[k]) return `changed at ${n.uid}`;
      n = parent;
    }
    return n.sourceUid || n.uid;
  }

  function difference(n,p) {
    if (!n.context || typeof n.context !== 'string' || n.context !== p.context) return null;
    const delta = k => Number.isFinite(n[k]) && Number.isFinite(p[k]) ? n[k]-p[k] : null;
    const change = k => n[k] == null || p[k] == null ? 'unknown' : n[k] === p[k] ? 'same' : 'changed';
    return {sharpe:delta('sharpe'),calmar:delta('calmar'),bp:delta('bp'),holdings:change('pattern'),trades:change('tradePattern')};
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {runData,buildGraph,family,links,visible,provenance,difference};
  }
  if (typeof window === 'undefined') return;

  const css = `
    .v5tree {color:#e3edf8; font:14px/1.45 system-ui,sans-serif; min-width:0; overflow-wrap:anywhere}
    .v5tree .vt-row {display:flex; align-items:center; flex-wrap:wrap; gap:6px; margin:8px 0}
    .v5tree button {font:inherit; font-size:13px; line-height:1.4; border-radius:7px; cursor:pointer;
      background:#10223a; color:inherit; border:1px solid #364c69; padding:6px 10px; width:auto}
    .v5tree button:hover,.v5tree button[aria-pressed=true] {background:#153e42; border-color:#29b9a3; color:#a6f8e6}
    .v5tree .vt-link {padding:2px 6px; font-variant-numeric:tabular-nums}
    .v5tree :is(button,summary):focus-visible {outline:2px solid white; outline-offset:2px}
    .v5tree .vt-hint {color:#adbed2; font-size:12px}
    .v5tree .vt-map {display:block; width:100%; height:clamp(310px,49vh,540px); background:#081525;
      border:1px solid #304562; border-radius:10px; box-sizing:border-box; touch-action:none;
      cursor:grab; user-select:none; overflow:hidden; font:13px system-ui,sans-serif}
    .v5tree .vt-map:active {cursor:grabbing}
    .v5tree .vt-map text {fill:#dce8f7; pointer-events:none; font-size:13px}
    .v5tree .vt-map [role=button] {cursor:pointer; outline:none}
    .v5tree .vt-map [role=button]:is(:focus-visible,:hover) rect {stroke:white; stroke-width:3}
    .v5tree .vt-map .vt-id {font-weight:700; font-variant-numeric:tabular-nums}
    .v5tree .vt-legend {column-gap:14px; color:#c9d6e6; font-size:13px}
    .v5tree details {margin-top:12px; border-top:1px solid #304562; padding:10px 0}
    .v5tree summary {cursor:pointer; font-weight:600; color:#b6f3e6}
    .v5tree .vt-founder {border-top:1px solid #253954; padding:7px 0; margin:0}
    .v5tree label {display:flex; flex-direction:column; font-size:12px; color:#adbed2; min-width:0}
    .v5tree select {max-width:min(19em,66vw);color:#eef6ff}
    .v5tree .vt-map .vt-meta {font:11px ui-monospace,monospace;fill:#b9c9da}
    @media(max-width:600px){.v5tree button {padding:6px 7px} .v5tree .vt-map {height:330px}
      .v5tree .vt-legend {column-gap:9px} .v5tree .vt-path {font-size:12px}}
  `;
  const views = new WeakMap();
  const modes = { focus: 'Family', ancestors: 'Trace to founders', descendants: 'Follow descendants', all: 'All recorded' };

  // All record values go through textContent or non-executable attributes.
  function html(parent, tag, text, cls) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    parent.append(el);
    return el;
  }
  function svg(parent, tag, attrs, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text != null) el.textContent = text;
    parent.append(el);
    return el;
  }
  function button(parent, text, action, label) {
    const el = html(parent, 'button', text);
    el.type = 'button';
    el.onclick = action;
    if (label) el.setAttribute('aria-label', label);
    return el;
  }

  // Keep the camera relative to the selected birth. New arrivals can grow a
  // lane or add a generation without moving the selection on the screen.
  function camera(map, layer, scene, view, selected, targets, graph) {
    const anchor = scene.points.get(selected);
    function paint() {
      const { x, y, scale } = view.camera;
      layer.setAttribute('transform', `translate(${x} ${y}) scale(${scale}) translate(${-anchor.x} ${-anchor.y})`);
    }
    function fit() {
      const w = map.clientWidth || 640, h = map.clientHeight || 400;
      const scale = Math.min(1.5, (w - 12) / scene.width, (h - 12) / scene.height);
      view.camera = { scale, x: w / 2 + (anchor.x - scene.width / 2) * scale,
        y: h / 2 + (anchor.y - scene.height / 2) * scale };
      paint();
    }
    function zoom(factor, x = map.clientWidth / 2, y = map.clientHeight / 2) {
      const cam = view.camera;
      const scale = Math.max(0.05, Math.min(5, cam.scale * factor));
      cam.x = x + (cam.x - x) * scale / cam.scale;
      cam.y = y + (cam.y - y) * scale / cam.scale;
      cam.scale = scale;
      paint();
    }
    if (view.camera) paint(); else fit();
    map.addEventListener('wheel', e => {
      e.preventDefault();
      const rect = map.getBoundingClientRect();
      zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - rect.left, e.clientY - rect.top);
    }, { passive: false });
    let drag;
    map.onpointerdown = e => {
      if (e.button !== 0 || !e.isPrimary) return;
      drag = { x: e.clientX, y: e.clientY, start: { ...view.camera }, id: e.pointerId, moved: false };
    };
    map.onpointermove = e => {
      if (drag?.id !== e.pointerId) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      drag.moved = true;
      map.setPointerCapture(e.pointerId);
      view.camera.x = drag.start.x + dx;
      view.camera.y = drag.start.y + dy;
      paint();
    };
    map.onpointerup = map.onpointercancel = () => { drag = null; };
    map.onkeydown = e => {
      const id = e.target.getAttribute('data-id') || selected;
      const node = graph.nodes.get(id);
      const keys = [...targets.keys()];
      const index = keys.indexOf(id);
      let next;
      if (e.shiftKey && e.key.startsWith('Arrow')) {
        view.camera.x += e.key === 'ArrowRight' ? -48 : e.key === 'ArrowLeft' ? 48 : 0;
        view.camera.y += e.key === 'ArrowDown' ? -48 : e.key === 'ArrowUp' ? 48 : 0;
        paint();
      } else switch (e.key) {
        case 'ArrowRight': next = node.children.find(k => targets.has(k)); break;
        case 'ArrowLeft': next = node.incoming.map(e => e.source).find(k => targets.has(k)); break;
        case 'ArrowDown': next = keys[(index + 1) % keys.length]; break;
        case 'ArrowUp': next = keys[(index + keys.length - 1) % keys.length]; break;
        case 'Enter': case ' ': targets.get(id).onclick(); break;
        case '+': case '=': zoom(1.25); break;
        case '-': zoom(0.8); break;
        case '0': fit(); break;
        default: return;
      }
      e.preventDefault();
      e.stopPropagation();
      if (next) {
        const p = scene.points.get(next), cam = view.camera;
        cam.x = map.clientWidth / 2 - (p.x - anchor.x) * cam.scale;
        cam.y = map.clientHeight / 2 - (p.y - anchor.y) * cam.scale;
        paint();
        targets.get(next).focus({ preventScroll: true });
      }
    };
    return { zoom, fit };
  }

  const W = 192, H = 74;
  function layout(graph,keys) {
    const columns = new Map(), points = new Map();
    for (const key of keys) {
      const level = graph.nodes.get(key).level;
      if (!columns.has(level)) columns.set(level,[]);
      columns.get(level).push(key);
    }
    let height = 0, width = 0;
    for (const column of columns.values()) {
      const x = width + W/2 + 12;
      column.forEach((key,i) => points.set(key,{x,y:12+H/2+i*(H+22)}));
      height = Math.max(height,column.length*(H+22));
      width += W+62;
    }
    return {points,width:width-38,height};
  }

  function drawLinks(layer,graph,scene,edges,selected,descendants) {
    for (const e of edges) {
      const a = scene.points.get(e.source), b = scene.points.get(e.target);
      const i = graph.nodes.get(e.target).incoming.indexOf(e);
      const start = a.x+W/2, end = b.x-W/2, y = b.y+(i?10:-10);
      const bend = (start+end)/2;
      const color = e.kind === 'import' ? '#ffbd65' : e.kind === 'variant' ? '#d99fff' :
        e.target === selected || descendants.has(e.source) ? '#6ae9d6' : '#7792ae';
      // Skip-generation edges run in the gutter between birth rows.
      const d = end-start <= 62 ? `M${start} ${a.y} C${bend} ${a.y} ${bend} ${y} ${end} ${y}` :
        `M${start} ${a.y} h15 V${a.y+H/2+6+5*i} H${end-22-6*i} V${y} H${end}`;
      const route = svg(layer,'path',{d,fill:'none',stroke:color,'stroke-width':2,
        'stroke-dasharray':e.kind==='import'?'7 4':i?'3 3':'none',
        'data-kind':e.kind,'data-parent':e.source,'data-child':e.target});
      svg(route,'title',{},`${e.kind}: ${e.source} → ${e.target}`);
      svg(layer,'path',{d:`M${end} ${y} l-8 -4 v8 Z`,fill:color});
    }
  }

  const shorten = (text,n) => text.length > n ? text.slice(0,n-1)+'…' : text;
  function drawNodes(layer,graph,scene,selected,anchor,descendants,pick) {
    const targets = new Map();
    for (const [key,{x,y}] of scene.points) {
      const n = graph.nodes.get(key), imports = n.sourceUid, founder = n.born === 0;
      const sign = n.variantOf ? 'Δ' : imports ? '⇢' : founder ? '◆' : n.incoming.length > 1 ? '⋈' : '●';
      const mark = {surviving:'✓',removed:'×',pending:'…',unknown:'?'}[status(n)];
      const moves = moved(n), last = moves.at(-1);
      const shift = last ? ` · ${letter(last.from)}→${letter(last.to)}` : '';
      const edits = n.mutation?.effective?.length ? ' Δ' : '';
      const color = key === selected ? '#fff' : descendants.has(key) ? '#67e5d2' : '#738aa5';
      const title = `${label(n)} · G${n.born??'?'} · ${n.source || n.operator || 'unknown'} · ${status(n)}${shift}`;
      const g = svg(layer,'g',{transform:`translate(${x-W/2} ${y-H/2})`,role:'button',
        'data-id':key,'aria-label':title,'aria-pressed':key===selected,tabindex:key===anchor?0:-1});
      targets.set(key,g);
      svg(g,'title',{},title);
      svg(g,'rect',{width:W,height:H,rx:8,stroke:color,'stroke-width':key===selected?3:1.5,
        'stroke-dasharray':n.pending?'5 4':'none',fill:key===selected?'#284867':descendants.has(key)?'#103837':'#142538'});
      svg(g,'text',{x:10,y:15,class:'vt-meta'},shorten(`${n.campaign || 'Run'} / ${n.arm} / ${n.seed??'?'}`,25));
      svg(g,'text',{x:10,y:32,class:'vt-id'},shorten(`${sign} ${n.id} · G${n.born??'?'} ${mark}${n.pareto?' ★':''}${edits}${shift}`,23));
      svg(g,'text',{x:10,y:49},shorten(n.name && n.name!==n.id?n.name:n.source||n.operator||'—',23));
      const homes = (n.islands||[]).map(letter).join(',');
      svg(g,'text',{x:10,y:65,class:'vt-meta'},shorten(`${letter(n.origin)} · ${status(n)} ${homes}${moves.length?` · ${moves.length} moves`:''}`,26));
      g.onclick = () => pick(key);
    }
    return targets;
  }

  function draw(container,graph,selected,key,archive,pick) {
    if (!graph.nodes.size) {container.textContent='No recorded births yet.';return}
    if (!graph.nodes.has(selected)) selected = graph.order[0];
    let view = views.get(container);
    if (!view || view.key !== key) {
      view = {key,mode:archive?'all':'focus'};
      views.set(container,view);
    }
    if (view.selected !== selected) view.camera = null;
    view.selected = selected;
    const focused = container.contains(document.activeElement) ? document.activeElement : null;
    const root = html(container,'div',null,'v5tree');
    container.replaceChildren(root);
    html(root,'style',css);
    const rows = Array.from(graph.nodes.values());
    const redraw = () => {view.camera=null;draw(container,graph,selected,key,archive,pick)};
    const filters = html(root,'div',null,'vt-row');
    function filter(name,text,values,display=String) {
      const label = html(filters,'label',text);
      const el = html(label,'select');
      el.dataset.filter=name;
      el.append(new Option('All',''));
      for (const value of values) el.append(new Option(display(value),value));
      if (!values.some(v=>String(v)===view[name])) view[name]='';
      el.value=view[name];
      el.onchange=()=>{view[name]=el.value;view.mode='all';redraw()};
    }
    if (archive) filter('campaign','Campaign',unique(rows.map(n=>n.campaign)));
    filter('founder','Founder lineage',rows.filter(n=>n.born===0).map(n=>n.uid),id=>label(graph.nodes.get(id)));
    filter('island','Island visited',unique(rows.flatMap(islands)).sort((a,b)=>a-b).map(letter));
    filter('generation','Born',unique(rows.map(n=>n.born).filter(Number.isInteger)).sort((a,b)=>a-b),g=>`G${g}`);
    filter('survival','Status',unique(rows.map(status)).concat(['pareto','extinct']));
    button(filters,'Reset',()=>{views.delete(container);redraw()});
    const controls=html(root,'div',null,'vt-row');
    const buttons = new Map();
    for (const [mode,text] of Object.entries(modes)) {
      const b = button(controls,text,()=>{view.mode=mode;redraw()});
      b.setAttribute('aria-pressed',view.mode===mode);
      buttons.set(text,b);
    }
    const toggle = button(controls,view.primary?'Show complete DAG':'Primary-parent tree',()=>{view.primary=!view.primary;redraw()});
    toggle.setAttribute('aria-pressed',!!view.primary);
    const keys=visible(graph,selected,view), descendants=family(graph,selected,'descendants');
    const n=graph.nodes.get(selected);
    html(root,'div',`${label(n)} · ${descendants.size-1} recorded descendants · ${keys.length} / ${rows.length} individuals shown. ${view.primary?'First parent only; filters and counts use the full DAG.':'Complete recorded links between visible individuals.'}`,'vt-hint');
    if (!keys.length) {html(root,'p','No matches. Reset filters to see the family.');return}
    const anchor = keys.includes(selected)?selected:keys[0];
    const scene=layout(graph,keys);
    const map=svg(root,'svg',{class:'vt-map',role:'group','aria-label':'Family graph. Arrow keys navigate, Enter selects.'});
    const layer=svg(map,'g',{});
    drawLinks(layer,graph,scene,links(graph,keys,view.primary),selected,descendants);
    const targets=drawNodes(layer,graph,scene,selected,anchor,descendants,pick);
    const {zoom,fit}=camera(map,layer,scene,view,anchor,targets,graph);
    buttons.set('−',button(controls,'−',()=>zoom(0.8),'Zoom out'));
    buttons.set('+',button(controls,'+',()=>zoom(1.25),'Zoom in'));
    buttons.set('Fit',button(controls,'Fit',fit));
    html(root,'div','◆ Founder · ⇢ Archive import (gold) · ⋈ Crossover (dotted second parent) · Δ Effective edit or G0 variant (purple) · A→B Last copy · ✓ Survivor · × Removed · ★ Pareto · ? Unknown · … Provisional','vt-legend');
    html(root,'p','Mint highlights descendants. Extinct means removed without a surviving descendant in this view’s data. Columns show ancestry depth, not time. Drag to pan · scroll or ± to zoom · arrows navigate · Enter selects · 0 fits.','vt-hint');
    if (focused) {
      const prior = focused.dataset?.filter;
      const restore = targets.get(focused.getAttribute('data-id')) || buttons.get(focused.textContent) ||
        (prior && filters.querySelector(`[data-filter="${prior}"]`));
      if (restore) restore.focus({preventScroll:true});
    }
  }

  const fmt = v => Number.isFinite(v) ? v.toFixed(3) : '—';
  const val = v => v === undefined ? '—' : v === null ? 'inactive' : String(v);
  function inspect(root,graph,id,pick) {
    const n=graph.nodes.get(id), byId=key=>graph.nodes.get(key);
    root.replaceChildren();
    root.scrollTop=0;
    html(root,'h2',label(n));
    html(root,'p',`${n.source || n.operator || 'Source unavailable'} · Born G${n.born??'?'} on ${letter(n.origin)} · ${status(n)}${n.removed!=null?` G${n.removed}`:''} · Pareto ${n.pareto??'—'}`);
    html(root,'p',`Genome ${n.genome??'—'} · ${n.validation??'—'} · Known through ${n.knownThrough??'—'}`);
    html(root,'p',`Context ${n.context??'—'} · ${n.start??'—'} to ${n.end??'—'}`);
    html(root,'p',`Active Sharpe ${fmt(n.sharpe)} · Calmar ${fmt(n.calmar)} · Portfolio ${fmt(n.portfolio)} · vs incumbent ${fmt(n.bp)} bp`);
    const ancestors=[...family(graph,id,'ancestors')].slice(1);
    const descendants=[...family(graph,id,'descendants')].slice(1);
    const living=descendants.filter(k=>byId(k).survivor);
    function list(title,keys,open=false) {
      const box=html(root,'details');
      html(box,'summary',`${title} · ${keys.length}`);
      box.open=open;
      for (const key of keys) button(box,label(byId(key)),()=>pick(key));
    }
    list('Original founders',ancestors.filter(k=>byId(k).born===0 && !byId(k).incoming.length));
    list('All ancestors',ancestors);
    list('Direct descendants',n.children);
    list('All descendants',descendants);
    list(`Surviving descendants in ${unique(living.map(k=>byId(k).campaign)).length} campaign(s)`,living);
    for (const edge of n.incoming) {
      const p=byId(edge.source), d=difference(n,p);
      html(root,'h3',edge.kind==='import'?'Historical import':edge.kind==='variant'?'Original of variant':'Parent');
      button(root,label(p),()=>pick(p.uid));
      html(root,'p',d ? `Δ Sharpe ${fmt(d.sharpe)} · Δ Calmar ${fmt(d.calmar)} · Δ advantage ${fmt(d.bp)} bp · Holdings ${d.holdings} · Trades ${d.trades}` : 'Different or unknown evaluation contexts. No fitness or behavior delta.');
    }
    html(root,'h3','Parameter inheritance');
    html(root,'p','Genealogical descent does not prove inheritance. Only recorded sources are traced. Equal values alone do not establish a source.');
    const wrap=html(root,'div');wrap.style.overflow='auto';
    const table=html(wrap,'table');
    function row(tag,values) {
      const tr=html(table,'tr');
      for (const v of values) html(tr,tag,v);
    }
    const parents=n.incoming.map(e=>byId(e.source));
    row('th',['Field',...parents.map(p=>p.id),'Final','Trace']);
    for (const [k,v] of Object.entries(n.genes || {})) {
      row('td',[k,...parents.map(p=>val(p.genes?.[k])),val(v),provenance(graph,n,k)]);
    }
    html(root,'h3','Island history');
    html(root,'p',(n.membership || []).map(m=>`G${m.generation} ${m.phase??''} ${letter(m.island)}`).join(' · ') || 'No recorded residence');
    for (const m of n.moves || []) html(root,'p',`G${m.generation} · ${m.id??'—'} ${letter(m.from)} → ${letter(m.to)} ${m.status}${m.out?` · displaced ${m.out}`:''}`);
    for (const [title,data] of [['Crossover sources',n.inheritance],['Mutation, activation & repairs',n.mutation],['Measurement & provenance',n]]) {
      const box=html(root,'details');html(box,'summary',title);html(box,'pre',JSON.stringify(data??'Unrecorded',null,2));
    }
  }

  function mount(data) {
    const graph=buildGraph(data), tree=document.getElementById('tree');
    const bar=html(tree.parentNode,'div');
    tree.before(bar);bar.style.gridColumn='1 / -1';
    const select=html(bar,'select');
    select.setAttribute('aria-label','Select an individual');
    for (const key of graph.order) select.append(new Option(label(graph.nodes.get(key)),key));
    button(bar,'Original focus',()=>pick(data.focus));
    select.onchange=()=>pick(select.value);
    function pick(id) {
      select.value=id;
      draw(tree,graph,id,'archive',true,pick);
      inspect(document.getElementById('inspect'),graph,id,pick);
    }
    pick(data.focus);
  }
  window.v5Family = {mount};
  window.drawTree = (container,run,index,id,pick) => {
    const graph=buildGraph(runData(run));
    draw(container,graph,id,run.runId||`${run.arm}/${run.seed}`,false,pick);
  };
})();
