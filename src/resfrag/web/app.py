"""Starlette + RDKit SVG + 3Dmol.js interactive CADD Fragment Dictionary web app."""

from __future__ import annotations

import functools
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from resfrag.query.engine import ResFragQueryEngine
from resfrag.web.complex3d import build_real_pdb_3d_scene


@functools.lru_cache(maxsize=2048)
def _render_fragment_svg(smiles: str, contacts_csv: str = "", width: int = 260, height: int = 165) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="260" height="165"></svg>'
    rdMolDraw2D.PrepareMolForDrawing(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.padding = 0.08
    opts.bondLineWidth = 1.6

    hl_atoms: list[int] = []
    hl_colors: dict[int, tuple[float, float, float]] = {}
    if contacts_csv:
        for tok in contacts_csv.split(","):
            tok = tok.strip()
            if tok.isdigit():
                idx = int(tok)
                if 0 <= idx < mol.GetNumAtoms():
                    hl_atoms.append(idx)
                    hl_colors[idx] = (0.98, 0.72, 0.52)  # warm coral highlight for contact atoms
    # Highlight [*] exit vectors in soft teal
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            idx = atom.GetIdx()
            if idx not in hl_colors:
                hl_atoms.append(idx)
            hl_colors[idx] = (0.55, 0.88, 0.85)

    drawer.DrawMolecule(mol, highlightAtoms=hl_atoms, highlightAtomColors=hl_colors)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ResFrag Atlas — CADD Residue-Fragment Dictionary</title>
<script src="https://3Dmol.org/build/3Dmol-min.js"></script>
<style>
  :root {
    --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f1f5f9;
    --accent:#38bdf8; --coral:#fb923c; --teal:#2dd4bf; --border:#334155;
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; }
  header h1 { margin:0; font-size:20px; letter-spacing:0.3px; }
  header .meta { font-size:13px; color:var(--muted); }
  .tabs { display:flex; gap:8px; }
  .tab { background:var(--card); border:1px solid var(--border); color:var(--text); padding:7px 14px; border-radius:8px; cursor:pointer; font-size:13px; }
  .tab.active { background:var(--accent); color:#0f172a; font-weight:600; border-color:var(--accent); }
  main { max-width:1400px; margin:0 auto; padding:18px 24px; }
  .aa-grid { display:grid; grid-template-columns:repeat(10, minmax(70px,1fr)); gap:8px; margin-bottom:16px; }
  @media (max-width:900px) { .aa-grid { grid-template-columns:repeat(5, 1fr); } }
  .aa-btn { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px 6px; text-align:center; cursor:pointer; transition:.15s; color:var(--text); }
  .aa-btn:hover { border-color:var(--accent); transform:translateY(-1px); }
  .aa-btn.active { border-color:var(--accent); box-shadow:0 0 0 2px rgba(56,189,248,.35); }
  .aa-btn .code { font-weight:700; font-size:15px; }
  .aa-btn .sub { font-size:11px; color:var(--muted); margin-top:2px; }
  .cat-acidic { border-top:3px solid #f87171; }
  .cat-basic { border-top:3px solid #60a5fa; }
  .cat-aromatic { border-top:3px solid #c084fc; }
  .cat-polar { border-top:3px solid #34d399; }
  .cat-hydrophobic { border-top:3px solid #fbbf24; }
  .cat-special { border-top:3px solid #94a3b8; }
  .controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:var(--card); padding:12px 14px; border-radius:10px; border:1px solid var(--border); margin-bottom:18px; }
  .controls label { font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px; }
  .controls select, .controls input { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fill, minmax(280px, 1fr)); gap:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }
  .card .svg-wrap { background:#fff; display:flex; justify-content:center; align-items:center; padding:6px; position:relative; }
  .card .badge { position:absolute; top:6px; left:6px; background:#0f172a; color:#fff; font-size:11px; padding:2px 7px; border-radius:99px; opacity:.9; }
  .card .body { padding:10px 12px; font-size:12px; display:flex; flex-direction:column; gap:6px; }
  .smiles { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11px; color:var(--teal); word-break:break-all; }
  .metrics { display:flex; flex-wrap:wrap; gap:6px; }
  .chip { background:#0f172a; border:1px solid var(--border); padding:2px 7px; border-radius:6px; font-size:11px; }
  .chip.hi { border-color:var(--coral); color:var(--coral); }
  .card-actions { display:flex; justify-content:space-between; align-items:center; margin-top:4px; }
  .btn-sm { background:#0f172a; color:var(--accent); border:1px solid var(--border); padding:4px 9px; border-radius:6px; cursor:pointer; font-size:11px; text-decoration:none; }
  .btn-sm:hover { border-color:var(--accent); }
  .legend { font-size:12px; color:var(--muted); margin-bottom:10px; }
  .dot-coral { display:inline-block; width:10px; height:10px; border-radius:50%; background:#faa977; margin-right:4px; }
  .dot-teal { display:inline-block; width:10px; height:10px; border-radius:50%; background:#8ce0d9; margin-right:4px; }
  .modal-bg { position:fixed; inset:0; background:rgba(0,0,0,.78); display:none; align-items:center; justify-content:center; z-index:99; }
  .modal { background:var(--card); border:1px solid var(--border); border-radius:12px; width:min(900px, 95vw); padding:16px; }
  #viewer3d { width:100%; height:440px; background:#0b1220; border-radius:8px; position:relative; border:1px solid var(--border); }
  .modal-toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin:8px 0 10px; font-size:12px; }
  .ex-pills { display:flex; flex-wrap:wrap; gap:6px; }
  .ex-pill { background:#0f172a; color:var(--text); border:1px solid var(--border); padding:4px 10px; border-radius:99px; cursor:pointer; font-size:11px; }
  .ex-pill.active { background:var(--accent); color:#0f172a; font-weight:600; border-color:var(--accent); }
  .toggles { display:flex; flex-wrap:wrap; gap:10px; color:var(--muted); align-items:center; }
  .toggles label { display:flex; align-items:center; gap:4px; cursor:pointer; }
  .legend3d { display:flex; flex-wrap:wrap; gap:14px; font-size:11px; color:var(--muted); margin-top:8px; align-items:center; }
  .sw { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:4px; vertical-align:middle; }
  .hidden { display:none !important; }
</style>
</head>
<body>
<header>
  <div>
    <h1>ResFrag Atlas <span style="color:var(--accent);font-weight:400;font-size:14px;">RCSB PDB Residue-Fragment Dictionary</span></h1>
    <div class="meta" id="dbMeta">Loading database summary...</div>
  </div>
  <div class="tabs">
    <button class="tab active" id="tabSingle" onclick="switchTab('single')">20-AA Dictionary</button>
    <button class="tab" id="tabPair" onclick="switchTab('pair')">Dual-Residue Bridges</button>
  </div>
</header>

<main>
  <section id="viewSingle">
    <div class="aa-grid" id="aaGrid"></div>
    <div class="controls">
      <label>Part
        <select id="partSel" onchange="loadLookup()">
          <option value="sidechain" selected>Sidechain</option>
          <option value="backbone_N">Backbone N (HBD)</option>
          <option value="backbone_O">Backbone O (HBA)</option>
        </select>
      </label>
      <label>Interaction
        <select id="itypeSel" onchange="loadLookup()">
          <option value="">All interactions</option>
          <option value="SaltBridge_Pos">SaltBridge_Pos</option>
          <option value="SaltBridge_Neg">SaltBridge_Neg</option>
          <option value="HBD">HBD (Lig donor)</option>
          <option value="HBA">HBA (Lig acceptor)</option>
          <option value="PiStacking_Parallel">PiStacking_Parallel</option>
          <option value="PiStacking_TShaped">PiStacking_TShaped</option>
          <option value="CationPi_LigCation">CationPi_LigCation</option>
          <option value="CationPi_ResCation">CationPi_ResCation</option>
          <option value="HalogenBond">HalogenBond</option>
          <option value="SulfurPi">SulfurPi</option>
          <option value="Hydrophobic">Hydrophobic</option>
        </select>
      </label>
      <label>Granularity
        <select id="levelSel" onchange="loadLookup()">
          <option value="building_block" selected>Building Block ([*] exit)</option>
          <option value="motif">Functional Motif</option>
          <option value="ring_core">Ring Core</option>
        </select>
      </label>
      <label>Sort By
        <select id="sortSel" onchange="loadLookup()">
          <option value="balanced" selected>Balanced (Support + PMI)</option>
          <option value="pmi">Specificity (PMI)</option>
          <option value="frequency">Cluster Frequency</option>
        </select>
      </label>
      <label>Min Clusters
        <input id="minCl" type="number" value="2" min="1" max="50" style="width:72px" onchange="loadLookup()" />
      </label>
      <label>Max MW
        <input id="maxMw" type="number" value="300" min="50" max="900" style="width:82px" onchange="loadLookup()" />
      </label>
    </div>
    <div class="legend"><span class="dot-coral"></span>Interacting atoms highlighted &nbsp;|&nbsp; <span class="dot-teal"></span><code>[*]</code> Synthetic exit vectors</div>
    <div class="cards" id="cardsSingle"></div>
  </section>

  <section id="viewPair" class="hidden">
    <div class="controls">
      <label>Residue 1 <select id="pairR1"></select></label>
      <label>Residue 2 <select id="pairR2"></select></label>
      <label>Min Clusters <input id="pairMinCl" type="number" value="1" min="1" style="width:72px" /></label>
      <button class="tab active" onclick="loadPair()">Search Bridges</button>
    </div>
    <div class="cards" id="cardsPair"></div>
  </section>
</main>

<div class="modal-bg" id="modalBg" onclick="if(event.target===this) closeModal()">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
      <div>
        <strong id="modalTitle">Real PDB 3D Interaction View</strong>
        <span id="modalSubtitle" style="font-size:12px;color:var(--muted);margin-left:8px;"></span>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <a id="rcsbLink" class="btn-sm" target="_blank" href="#">Open on RCSB</a>
        <button class="btn-sm" onclick="closeModal()">Close</button>
      </div>
    </div>
    <div class="modal-toolbar">
      <div class="ex-pills" id="exPills"></div>
      <div class="toggles">
        <label><input type="checkbox" id="chkPocket" checked onchange="renderCurrent3D()" /> Pocket (5.5 A)</label>
        <label><input type="checkbox" id="chkFullLig" checked onchange="renderCurrent3D()" /> Full Ligand</label>
        <label><input type="checkbox" id="chkLabels" checked onchange="renderCurrent3D()" /> Distance Labels</label>
      </div>
    </div>
    <div id="viewer3d"></div>
    <div class="legend3d">
      <span><span class="sw" style="background:#38bdf8"></span>Target Amino Acid</span>
      <span><span class="sw" style="background:#10b981"></span>Interacting Fragment</span>
      <span><span class="sw" style="background:#94a3b8"></span>Rest of Full Ligand</span>
      <span><span class="sw" style="background:#475569"></span>Pocket Context</span>
      <span><span class="sw" style="background:#facc15"></span>H-Bond / <span class="sw" style="background:#f472b6"></span>Salt Bridge / <span class="sw" style="background:#c084fc"></span>Pi Interaction</span>
    </div>
    <div id="modalMeta" style="font-size:12px;color:var(--muted);margin-top:6px;"></div>
  </div>
</div>

<script>
const AAS = [
  ['ASP','acidic'],['GLU','acidic'],
  ['ARG','basic'],['LYS','basic'],['HIS','aromatic'],
  ['PHE','aromatic'],['TYR','aromatic'],['TRP','aromatic'],
  ['SER','polar'],['THR','polar'],['ASN','polar'],['GLN','polar'],
  ['ALA','hydrophobic'],['VAL','hydrophobic'],['LEU','hydrophobic'],['ILE','hydrophobic'],['MET','hydrophobic'],
  ['CYS','special'],['PRO','special'],['GLY','special']
];
let selectedAA = 'ASP';
let aaCounts = {};
let lastSingleRows = [];
let lastPairRows = [];

async function init() {
  const ov = await (await fetch('/api/overview')).json();
  const m = ov.metadata || {};
  if (Number(m.unique_pdbs || 0) >= 10000) {
    document.getElementById('minCl').value = '5';
    document.getElementById('pairMinCl').value = '3';
  }
  document.getElementById('dbMeta').textContent =
    `PDBs: ${m.unique_pdbs||0} | 30% Clusters: ${m.unique_clusters||0} | Fragments: ${m.unique_fragments||0} | Dual-Residue Bridges: ${m.pair_buckets||0}`;
  for (const r of (ov.amino_acids||[])) aaCounts[r.residue] = r.druglike_cluster_hits;

  const grid = document.getElementById('aaGrid');
  const p1 = document.getElementById('pairR1');
  const p2 = document.getElementById('pairR2');
  AAS.forEach(([code, cat]) => {
    const b = document.createElement('button');
    b.className = `aa-btn cat-${cat}` + (code===selectedAA?' active':'');
    b.dataset.aa = code;
    b.innerHTML = `<div class="code">${code}</div><div class="sub">${aaCounts[code]||0} hits</div>`;
    b.onclick = () => { selectedAA = code; document.querySelectorAll('.aa-btn').forEach(x=>x.classList.toggle('active', x.dataset.aa===code)); loadLookup(); };
    grid.appendChild(b);
    p1.add(new Option(code, code, code==='ARG', code==='ARG'));
    p2.add(new Option(code, code, code==='TYR', code==='TYR'));
  });
  loadLookup();
}

function switchTab(t) {
  document.getElementById('viewSingle').classList.toggle('hidden', t!=='single');
  document.getElementById('viewPair').classList.toggle('hidden', t!=='pair');
  document.getElementById('tabSingle').classList.toggle('active', t==='single');
  document.getElementById('tabPair').classList.toggle('active', t==='pair');
  if (t==='pair') loadPair();
}

async function loadLookup() {
  const qs = new URLSearchParams({
    residue: selectedAA,
    part: document.getElementById('partSel').value,
    itype: document.getElementById('itypeSel').value,
    level: document.getElementById('levelSel').value,
    sort: document.getElementById('sortSel').value,
    min_clusters: document.getElementById('minCl').value,
    mw_max: document.getElementById('maxMw').value,
    top: 30
  });
  const rows = await (await fetch('/api/lookup?' + qs)).json();
  lastSingleRows = rows;
  const box = document.getElementById('cardsSingle');
  if (!rows.length) { box.innerHTML = '<div style="color:var(--muted)">No matching fragments for these filters. Try lowering Min Clusters.</div>'; return; }
  box.innerHTML = rows.map((r, idx) => {
    const cstr = (r.contact_atom_idxs||[]).join(',');
    const ex = (r.exemplars||[])[0];
    const exLink = ex ? `<a class="btn-sm" target="_blank" href="https://www.rcsb.org/structure/${ex.pdb_id}">${ex.pdb_id}:${ex.ligand_ccd} (${Number(ex.resolution||0).toFixed(2)}A)</a>` : '';
    return `<div class="card">
      <div class="svg-wrap">
        <span class="badge">${r.interaction_type}</span>
        <img src="/api/svg?smiles=${encodeURIComponent(r.attachment_smiles)}&contacts=${encodeURIComponent(cstr)}" alt="${r.smiles}" />
      </div>
      <div class="body">
        <div class="smiles">${r.attachment_smiles}</div>
        <div class="metrics">
          <span class="chip hi">${r.nr_count} clusters</span>
          <span class="chip">PMI ${r.pmi_score>=0?'+':''}${r.pmi_score.toFixed(2)}</span>
          <span class="chip">O/E ${r.enrichment_ratio.toFixed(1)}x</span>
          <span class="chip">MW ${Math.round(r.mw)}</span>
          <span class="chip">cLogP ${r.clogp.toFixed(1)}</span>
          <span class="chip">SA ${r.sa_score.toFixed(1)}</span>
        </div>
        <div class="card-actions">
          ${exLink}
          <button class="btn-sm" onclick="openSingle3D(${idx})">3D Interaction</button>
        </div>
      </div>
    </div>`;
  }).join('');
}

async function loadPair() {
  const qs = new URLSearchParams({
    res1: document.getElementById('pairR1').value,
    res2: document.getElementById('pairR2').value,
    min_clusters: document.getElementById('pairMinCl').value,
    top: 24
  });
  const rows = await (await fetch('/api/pair?' + qs)).json();
  lastPairRows = rows;
  const box = document.getElementById('cardsPair');
  if (!rows.length) { box.innerHTML = '<div style="color:var(--muted)">No bridging fragments found for this residue pair in current DB.</div>'; return; }
  box.innerHTML = rows.map((r, idx) => `
    <div class="card">
      <div class="svg-wrap">
        <span class="badge">${r.res1}(${r.itype1}) + ${r.res2}(${r.itype2})</span>
        <img src="/api/svg?smiles=${encodeURIComponent(r.attachment_smiles)}" alt="${r.smiles}" />
      </div>
      <div class="body">
        <div class="smiles">${r.attachment_smiles}</div>
        <div class="metrics">
          <span class="chip hi">${r.nr_count} clusters</span>
          <span class="chip">MW ${Math.round(r.mw)}</span>
          <span class="chip">cLogP ${r.clogp.toFixed(1)}</span>
          <span class="chip">TPSA ${Math.round(r.tpsa)}</span>
        </div>
        <div class="card-actions">
          <a class="btn-sm" target="_blank" href="https://www.rcsb.org/structure/${r.exemplar_pdb}">${r.exemplar_pdb}:${r.exemplar_ccd}</a>
          <button class="btn-sm" onclick="openPair3D(${idx})">3D Interaction</button>
        </div>
      </div>
    </div>`).join('');
}

let currentExemplars = [];
let currentScene = null;
let currentQueryCtx = null;

async function openSingle3D(idx) {
  const r = lastSingleRows[idx];
  if (!r) return;
  await open3D(r.residue, r.frag_id, r.part, r.interaction_type, r.smiles);
}

async function openPair3D(idx) {
  const r = lastPairRows[idx];
  if (!r || !r.exemplar_pdb) return;
  currentQueryCtx = {
    residue: r.res1, fragId: r.frag_id, part: r.part1, itype: r.itype1,
    fragSmiles: r.smiles || '',
    res2: r.res2, part2: r.part2, itype2: r.itype2,
  };
  currentExemplars = [{
    pdb_id: r.exemplar_pdb,
    chain_id: '',
    res_seq: 0,
    ligand_ccd: r.exemplar_ccd,
    resolution: r.median_resolution,
    ligand_smiles: r.smiles,
  }];
  document.getElementById('modalBg').style.display = 'flex';
  document.getElementById('exPills').innerHTML =
    `<button class="ex-pill active" id="exPill0">${r.exemplar_pdb}:${r.exemplar_ccd}</button>`;
  await loadExemplarScene(0);
}

async function open3D(residue, fragId, part, itype, fragSmiles) {
  currentQueryCtx = { residue, fragId, part, itype, fragSmiles: fragSmiles || '' };
  document.getElementById('modalBg').style.display = 'flex';
  document.getElementById('modalTitle').textContent = `Loading real PDB 3D interaction for ${residue} (${itype})...`;
  document.getElementById('modalSubtitle').textContent = '';
  document.getElementById('exPills').innerHTML = '';
  document.getElementById('viewer3d').innerHTML = '';

  const qs = new URLSearchParams({ residue, frag_id: fragId, part, itype });
  currentExemplars = await (await fetch('/api/exemplars?' + qs)).json();
  if (!currentExemplars.length) {
    document.getElementById('modalTitle').textContent = `${residue} — No PDB exemplars found`;
    return;
  }

  const pills = document.getElementById('exPills');
  pills.innerHTML = currentExemplars.map((ex, i) =>
    `<button class="ex-pill${i===0?' active':''}" id="exPill${i}" onclick="loadExemplarScene(${i})">${ex.pdb_id}:${ex.ligand_ccd} (${Number(ex.resolution||0).toFixed(2)} A)</button>`
  ).join('');

  await loadExemplarScene(0);
}

async function loadExemplarScene(idx) {
  document.querySelectorAll('.ex-pill').forEach((el, i) => el.classList.toggle('active', i === idx));
  const ex = currentExemplars[idx];
  const ctx = currentQueryCtx;
  document.getElementById('rcsbLink').href = `https://www.rcsb.org/structure/${ex.pdb_id}`;
  document.getElementById('modalTitle').textContent = `Fetching real 3D structure ${ex.pdb_id}:${ex.ligand_ccd}...`;
  document.getElementById('viewer3d').innerHTML = '';

  const paramsObj = {
    pdb_id: ex.pdb_id,
    chain_id: ex.chain_id || '',
    res_seq: ex.res_seq || 0,
    ligand_ccd: ex.ligand_ccd,
    frag_smiles: ctx.fragSmiles,
    part: ctx.part,
    itype: ctx.itype,
    res_name: ctx.residue,
  };
  if (ctx.res2) {
    paramsObj.res2 = ctx.res2;
    paramsObj.part2 = ctx.part2 || 'sidechain';
    paramsObj.itype2 = ctx.itype2 || 'HBD';
  }
  const qs = new URLSearchParams(paramsObj);
  const resp = await fetch('/api/complex3d?' + qs);
  if (resp.ok) {
    currentScene = await resp.json();
    currentScene._exemplar = ex;
    renderCurrent3D();
  } else {
    currentScene = { is_fallback: true, fallback_mol: ex.canonical_3d_mol || null, _exemplar: ex };
    renderCurrent3D();
  }
}

function renderCurrent3D() {
  const vEl = document.getElementById('viewer3d');
  vEl.innerHTML = '';
  if (!currentScene || !window.$3Dmol) return;
  const ex = currentScene._exemplar;
  const viewer = $3Dmol.createViewer(vEl, { backgroundColor: '#0b1220' });

  if (currentScene.is_fallback) {
    document.getElementById('modalTitle').textContent = `${ex.residue || ''} — ${ex.pdb_id}:${ex.ligand_ccd}`;
    document.getElementById('modalMeta').textContent = ex.ligand_smiles ? `Full ligand SMILES: ${ex.ligand_smiles}` : '';
    if (currentScene.fallback_mol) {
      document.getElementById('modalSubtitle').textContent = '(Local-frame fragment template)';
      viewer.addModel(currentScene.fallback_mol, 'sdf');
      viewer.setStyle({}, { stick: { radius: 0.22, colorscheme: 'greenCarbon' } });
      viewer.resize();
      viewer.zoomTo();
      viewer.render();
    } else {
      document.getElementById('modalSubtitle').textContent = 'Could not load 3D structure from RCSB — check network or click Open on RCSB.';
    }
    return;
  }

  const sc = currentScene;
  const showPocket = document.getElementById('chkPocket').checked;
  const showFullLig = document.getElementById('chkFullLig').checked;
  const showLabels = document.getElementById('chkLabels').checked;

  const pairHeader = sc.second_residue
    ? ` + ${sc.second_residue.res_name} ${sc.second_residue.res_seq} (${sc.second_residue.chain_id})`
    : '';
  document.getElementById('modalTitle').textContent =
    `${sc.pdb_id} (${sc.resolution || '?'} A) — ${sc.res_name} ${sc.res_seq} (${sc.chain_id})${pairHeader} ↔ ${sc.ligand_ccd}`;
  document.getElementById('modalSubtitle').textContent = `${sc.part} · ${sc.interaction_type}`;

  // 1. Surrounding binding pocket context (subtle thin gray sticks)
  if (showPocket && sc.pocket_pdb) {
    const mPocket = viewer.addModel(sc.pocket_pdb, 'pdb');
    mPocket.setStyle({}, {
      stick: { radius: 0.08, colorscheme: 'grayCarbon', opacity: 0.45 },
      line: { color: '#475569', opacity: 0.5 }
    });
  }

  const focusModels = [];

  // 2. Real Target Amino Acid 1 (bold sky-blue carbon sticks)
  const mTarget = viewer.addModel(sc.target_residue_pdb, 'pdb');
  mTarget.setStyle({}, {
    stick: { radius: 0.22, colorscheme: 'cyanCarbon' },
    sphere: { scale: 0.22, colorscheme: 'cyanCarbon' }
  });
  focusModels.push(mTarget);
  if (showLabels) {
    const tAtoms = mTarget.selectedAtoms({});
    const tPos = tAtoms.length
      ? { x: tAtoms[0].x, y: tAtoms[0].y + 0.9, z: tAtoms[0].z }
      : { x: sc.focus_center[0], y: sc.focus_center[1] + 1.5, z: sc.focus_center[2] };
    viewer.addLabel(`${sc.res_name} ${sc.res_seq} (${sc.chain_id})`, {
      position: tPos,
      fontSize: 12,
      fontColor: '#7dd3fc',
      backgroundColor: '#0f172a',
      backgroundOpacity: 0.78,
      borderColor: '#38bdf8',
      borderThickness: 1,
    });
  }

  // 2b. Optional Second Bridging Amino Acid (bold violet carbon sticks)
  if (sc.second_residue && sc.second_residue.pdb_block) {
    const mTarget2 = viewer.addModel(sc.second_residue.pdb_block, 'pdb');
    mTarget2.setStyle({}, {
      stick: { radius: 0.22, colorscheme: 'magentaCarbon' },
      sphere: { scale: 0.22, colorscheme: 'magentaCarbon' }
    });
    focusModels.push(mTarget2);
    if (showLabels) {
      const t2Atoms = mTarget2.selectedAtoms({});
      if (t2Atoms.length) {
        viewer.addLabel(`${sc.second_residue.res_name} ${sc.second_residue.res_seq} (${sc.second_residue.chain_id})`, {
          position: { x: t2Atoms[0].x, y: t2Atoms[0].y + 0.9, z: t2Atoms[0].z },
          fontSize: 12,
          fontColor: '#f5d0fe',
          backgroundColor: '#0f172a',
          backgroundOpacity: 0.78,
          borderColor: '#e879f9',
          borderThickness: 1,
        });
      }
    }
  }

  // 3. Full Real Crystal Ligand (muted translucent slate sticks, or bold green if fragment_sdf absent)
  let mLig = null;
  if (showFullLig || !sc.fragment_sdf) {
    mLig = sc.ligand_sdf
      ? viewer.addModel(sc.ligand_sdf, 'sdf')
      : viewer.addModel(sc.ligand_pdb, 'pdb');
    if (sc.fragment_sdf) {
      mLig.setStyle({}, { stick: { radius: 0.13, colorscheme: 'default', opacity: 0.55 } });
    } else {
      mLig.setStyle({}, {
        stick: { radius: 0.23, colorscheme: 'greenCarbon' },
        sphere: { scale: 0.22, colorscheme: 'greenCarbon' }
      });
    }
  }

  // 4. Highlighted Interacting Fragment in exact real PDB coordinates (bold emerald-green sticks)
  let mFrag = null;
  if (sc.fragment_sdf) {
    mFrag = viewer.addModel(sc.fragment_sdf, 'sdf');
    mFrag.setStyle({}, {
      stick: { radius: 0.25, colorscheme: 'greenCarbon' },
      sphere: { scale: 0.24, colorscheme: 'greenCarbon' }
    });
    focusModels.push(mFrag);
  } else if (mLig) {
    focusModels.push(mLig);
  }

  // 5. Real 3D Dashed Interaction Lines + Distance Labels
  for (const line of (sc.interactions || [])) {
    const p1 = { x: line.start[0], y: line.start[1], z: line.start[2] };
    const p2 = { x: line.end[0], y: line.end[1], z: line.end[2] };
    viewer.addCylinder({
      start: p1,
      end: p2,
      radius: 0.06,
      fromCap: 1,
      toCap: 1,
      dashed: true,
      dashLength: 0.22,
      gapLength: 0.16,
      color: line.color || '#facc15',
    });
    if (showLabels) {
      viewer.addLabel(`${line.res_atom}···${line.lig_atom} ${line.label}`, {
        position: { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2, z: (p1.z + p2.z) / 2 },
        fontSize: 11,
        fontColor: line.color || '#fde047',
        backgroundColor: '#0f172a',
        backgroundOpacity: 0.85,
      });
    }
  }

  // Zoom onto BOTH target amino acid(s) AND interacting fragment/ligand so neither is clipped!
  viewer.resize();
  try {
    viewer.zoomTo({ model: focusModels });
    viewer.zoom(0.84);
  } catch (e) {
    viewer.zoomTo();
  }
  viewer.render();

  const intSummary = (sc.interactions || []).map(x => `${x.res_atom}···${x.lig_atom} (${x.distance} A)`).join(' | ');
  document.getElementById('modalMeta').textContent =
    `Pocket context: ${sc.pocket_residue_count} surrounding residues | Contacts: ${intSummary || 'N/A'}` +
    (ex.ligand_smiles ? ` | Ligand SMILES: ${ex.ligand_smiles}` : '');
}
function closeModal() { document.getElementById('modalBg').style.display = 'none'; }
init();
</script>
</body>
</html>
"""


def create_app(
    db_path: str | Path,
    mmcif_dir: str | Path | None = None,
    ccd_dir: str | Path | None = None,
    ccd_index_db: str | Path | None = None,
) -> Starlette:
    db_p = Path(db_path).resolve()
    eng = ResFragQueryEngine(db_p)
    mmcif_p = Path(mmcif_dir) if mmcif_dir else (db_p.parent / "mmcif")
    ccd_p = Path(ccd_dir) if ccd_dir else (db_p.parent / "ccd")
    ccd_idx_p = Path(ccd_index_db) if ccd_index_db else (db_p.parent.parent / "shared" / "ccd_index.sqlite")

    async def index(_: Request) -> HTMLResponse:
        return HTMLResponse(_INDEX_HTML)

    async def api_overview(_: Request) -> JSONResponse:
        return JSONResponse(eng.get_overview())

    async def api_lookup(req: Request) -> JSONResponse:
        q = req.query_params
        residue = q.get("residue", "ASP")
        part = q.get("part", "sidechain")
        itype = q.get("itype", "").strip()
        level = q.get("level", "building_block")
        sort_by = q.get("sort", "balanced")
        min_cl = int(q.get("min_clusters", "1") or "1")
        mw_max_s = q.get("mw_max", "").strip()
        mw_max = float(mw_max_s) if mw_max_s else None
        top_k = min(100, int(q.get("top", "24") or "24"))
        rows = eng.lookup_residue_fragments(
            residue=residue,
            part=part,
            interaction_types=[itype] if itype else None,
            frag_level=level,
            sort_by=sort_by,
            min_nr_clusters=min_cl,
            mw_max=mw_max,
            top_k=top_k,
        )
        return JSONResponse(rows)

    async def api_pair(req: Request) -> JSONResponse:
        q = req.query_params
        rows = eng.lookup_residue_pair_fragments(
            res1=q.get("res1", "ARG"),
            res2=q.get("res2", "TYR"),
            min_nr_clusters=int(q.get("min_clusters", "1") or "1"),
            top_k=min(100, int(q.get("top", "24") or "24")),
        )
        return JSONResponse(rows)

    async def api_exemplars(req: Request) -> JSONResponse:
        q = req.query_params
        rows = eng.get_3d_exemplars(
            residue=q.get("residue", "ASP"),
            frag_id=q.get("frag_id", ""),
            part=q.get("part", "sidechain"),
            interaction_type=q.get("itype") or None,
            top_k=3,
        )
        return JSONResponse(rows)

    async def api_complex3d(req: Request) -> JSONResponse:
        q = req.query_params
        pdb_id = q.get("pdb_id", "").strip()
        chain_id = q.get("chain_id", "").strip()
        res_seq = int(q.get("res_seq", "0") or "0")
        ligand_ccd = q.get("ligand_ccd", "").strip()
        frag_smiles = q.get("frag_smiles", "").strip()
        part = q.get("part", "sidechain").strip()
        itype = q.get("itype", "HBD").strip()
        res_name_hint = q.get("res_name", "").strip() or None
        res2 = q.get("res2", "").strip() or None
        part2 = q.get("part2", "").strip() or None
        itype2 = q.get("itype2", "").strip() or None
        scene = build_real_pdb_3d_scene(
            pdb_id=pdb_id,
            chain_id=chain_id,
            res_seq=res_seq,
            ligand_ccd=ligand_ccd,
            frag_smiles=frag_smiles,
            part=part,
            itype=itype,
            mmcif_dir=mmcif_p,
            ccd_dir=ccd_p,
            ccd_index_db=ccd_idx_p if ccd_idx_p.exists() else None,
            res_name_hint=res_name_hint,
            res2=res2,
            part2=part2,
            itype2=itype2,
        )
        if scene is None:
            return JSONResponse({"error": "Real PDB structure not available locally"}, status_code=404)
        return JSONResponse(scene)

    async def api_svg(req: Request) -> Response:
        smiles = req.query_params.get("smiles", "")
        contacts = req.query_params.get("contacts", "")
        svg = _render_fragment_svg(smiles, contacts)
        return Response(content=svg, media_type="image/svg+xml")

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/overview", api_overview),
            Route("/api/lookup", api_lookup),
            Route("/api/pair", api_pair),
            Route("/api/exemplars", api_exemplars),
            Route("/api/complex3d", api_complex3d),
            Route("/api/svg", api_svg),
        ]
    )
