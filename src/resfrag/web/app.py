"""Starlette + RDKit SVG + 3Dmol.js interactive CADD Fragment Dictionary web app."""

from __future__ import annotations

import functools
import json
import tempfile
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from resfrag.pocket.analyzer import analyze_and_seed_pocket, is_medchem_clean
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
  .cat-backbone { border-top:3px solid #2dd4bf; background:linear-gradient(135deg,#1e293b,#0f2937); }
  .bb-bar { display:flex; align-items:center; gap:10px; margin-bottom:12px; }
  .bb-btn { background:linear-gradient(135deg,#1e293b,#0f2937); border:1px solid #2dd4bf; border-radius:8px; padding:8px 14px; cursor:pointer; color:var(--text); display:flex; align-items:center; gap:10px; font-size:13px; transition:.15s; }
  .bb-btn:hover { transform:translateY(-1px); box-shadow:0 0 0 2px rgba(45,212,191,.3); }
  .bb-btn.active { border-color:var(--accent); box-shadow:0 0 0 2px rgba(56,189,248,.45); }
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
  .pocket-layout { display:grid; grid-template-columns: 1.45fr 1fr; gap:16px; align-items:start; }
  @media (max-width:1000px) { .pocket-layout { grid-template-columns:1fr; } }
  #pocketViewer3d { width:100%; height:560px; background:#0b1220; border-radius:10px; position:relative; border:1px solid var(--border); }
  .seed-list { max-height:560px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; padding-right:4px; }
  .seed-item { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 12px; cursor:pointer; transition:.15s; font-size:12px; }
  .seed-item:hover { border-color:var(--accent); }
  .seed-item.active { border-color:#10b981; box-shadow:0 0 0 2px rgba(16,185,129,.35); }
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
    <button class="tab" id="tabPocket" onclick="switchTab('pocket')">Pocket 3D Seeder</button>
    <button class="tab" id="tabSmiles" onclick="switchTab('smiles')">SMILES Profiler</button>
  </div>
</header>

<main>
  <section id="viewSingle">
    <div class="bb-bar">
      <button class="bb-btn" id="btnBackbone" onclick="selectBackbone()">
        <strong style="color:#2dd4bf">BACKBONE (N–H / C=O)</strong>
        <span id="bbHitsSub" style="font-size:11px;color:var(--muted)">All 20 AAs pooled</span>
      </button>
      <span style="font-size:12px;color:var(--muted)">Click BACKBONE for universal peptide-backbone / hinge binders, or select any amino acid below (includes both sidechain &amp; backbone hits):</span>
    </div>
    <div class="aa-grid" id="aaGrid"></div>
    <div class="controls">
      <label>Part
        <select id="partSel" onchange="loadLookup()">
          <option value="all" selected>All (Sidechain + Backbone)</option>
          <option value="sidechain">Sidechain Only</option>
          <option value="backbone">Backbone (N + O)</option>
          <option value="backbone_N">Backbone N (HBD → Lig HBA)</option>
          <option value="backbone_O">Backbone O (HBA → Lig HBD/XB)</option>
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
      <label style="flex-direction:row;align-items:center;gap:6px;margin-top:14px;color:var(--text);">
        <input type="checkbox" id="chkCleanSingle" onchange="loadLookup()" /> Oral MedChem Clean
      </label>
      <button class="btn-sm" style="margin-top:14px" onclick="exportSingleCsv()">Export CSV</button>
      <button class="btn-sm" style="margin-top:14px" onclick="exportSingleSdf()">Export .SDF</button>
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

  <section id="viewPocket" class="hidden">
    <div class="controls">
      <label>RCSB PDB ID
        <input id="pkPdbId" type="text" value="3PTB" placeholder="e.g. 3PTB, 1IEP" style="width:100px" />
      </label>
      <label>Or Upload .pdb / .cif
        <input id="pkFile" type="file" accept=".pdb,.cif,.ent,.mmcif" style="width:190px;padding:4px" />
      </label>
      <label>Ref Ligand CCD (optional)
        <input id="pkLig" type="text" placeholder="auto-detect" style="width:100px" />
      </label>
      <label>Center x,y,z (optional)
        <input id="pkCenter" type="text" placeholder="e.g. 12,34,56" style="width:120px" />
      </label>
      <label>Max Placed
        <input id="pkMax" type="number" value="25" min="5" max="80" style="width:70px" />
      </label>
      <label style="flex-direction:row;align-items:center;gap:6px;margin-top:14px;color:var(--text);">
        <input type="checkbox" id="pkClean" checked /> Oral MedChem Clean
      </label>
      <button class="tab active" style="margin-top:12px" onclick="runPocketSeeder()">Generate 3D Fragment Cloud</button>
      <button class="tab" id="btnDlSdf" style="margin-top:12px" disabled onclick="downloadPocketSdf()">Download .SDF</button>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:12px;font-size:12px;color:var(--muted);">
      <span>Quick presets:</span>
      <button class="btn-sm" onclick="presetPocket('3PTB','BEN')">3PTB (Trypsin S1)</button>
      <button class="btn-sm" onclick="presetPocket('1IEP','STI')">1IEP (ABL Kinase)</button>
      <button class="btn-sm" onclick="presetPocket('7AEY','R8T')">7AEY (Neuraminidase)</button>
      <span style="margin-left:auto;display:flex;gap:12px;align-items:center;">
        <label style="display:flex;align-items:center;gap:4px;cursor:pointer;"><input type="checkbox" id="pkShowRef" checked onchange="renderPocket3D()" /> Native Ligand (Translucent)</label>
        <label style="display:flex;align-items:center;gap:4px;cursor:pointer;"><input type="checkbox" id="pkShowAll" checked onchange="renderPocket3D()" /> Show All Seeds</label>
      </span>
    </div>
    <div id="pkStatus" style="font-size:12px;color:var(--accent);margin-bottom:10px;">
      Enter any 4-letter RCSB PDB ID or upload a local .pdb/.cif file to project clash-free 3D ResFrag fragments directly into the binding pocket.
    </div>
    <div class="pocket-layout">
      <div>
        <div id="pocketViewer3d"></div>
        <div class="legend3d">
          <span><span class="sw" style="background:#38bdf8"></span>Pocket Hotspots</span>
          <span><span class="sw" style="background:#10b981"></span>Selected 3D Fragment Seed</span>
          <span><span class="sw" style="background:#fbbf24"></span>Other Placed Seeds</span>
          <span><span class="sw" style="background:#94a3b8"></span>Native Reference Ligand (stripped for clash check)</span>
        </div>
      </div>
      <div class="seed-list" id="pkSeedList"></div>
    </div>
  </section>

  <section id="viewSmiles" class="hidden">
    <div class="controls">
      <label>Fragment SMILES
        <input id="smQuery" type="text" value="O=C([O-])c1ccccc1" placeholder="Enter SMILES..." style="width:260px" />
      </label>
      <label>Target Residue (for Bioisosteres)
        <select id="smRes"></select>
      </label>
      <label>Max Tanimoto
        <input id="smTan" type="number" value="0.45" min="0.05" max="0.95" step="0.05" style="width:76px" />
      </label>
      <button class="tab active" style="margin-top:12px" onclick="runSmilesProfile()">Profile & Find Bioisosteres</button>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;font-size:12px;color:var(--muted);align-items:center;">
      <span>Examples:</span>
      <button class="btn-sm" onclick="presetSmiles('O=C([O-])c1ccccc1','ARG')">Benzoate @ ARG</button>
      <button class="btn-sm" onclick="presetSmiles('c1ccccc1','PHE')">Phenyl @ PHE</button>
      <button class="btn-sm" onclick="presetSmiles('c1ccncc1','HIS')">Pyridine @ HIS</button>
      <button class="btn-sm" onclick="presetSmiles('NC(=[NH2+])N','ASP')">Guanidinium @ ASP</button>
    </div>
    <div class="pocket-layout">
      <div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;">
        <strong style="color:var(--accent)">20-Amino-Acid Preference Profile (across 82,768 PDBs)</strong>
        <div id="smExplainBox" style="margin-top:10px;font-size:12px;">Click "Profile & Find Bioisosteres" to analyze.</div>
      </div>
      <div>
        <div style="font-size:13px;font-weight:600;color:var(--teal);margin-bottom:8px;">PDB-Validated Bioisosteric Replacements</div>
        <div class="cards" id="smIsoCards"></div>
      </div>
    </div>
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
  const bbSum = ov.backbone_summary || {};
  document.getElementById('bbHitsSub').textContent =
    `${Number(bbSum.druglike_cluster_hits||0).toLocaleString()} hits · ${Number(bbSum.unique_building_blocks||0).toLocaleString()} fragments`;

  const grid = document.getElementById('aaGrid');
  const p1 = document.getElementById('pairR1');
  const p2 = document.getElementById('pairR2');
  const smR = document.getElementById('smRes');
  AAS.forEach(([code, cat]) => {
    const b = document.createElement('button');
    b.className = `aa-btn cat-${cat}` + (code===selectedAA?' active':'');
    b.dataset.aa = code;
    b.innerHTML = `<div class="code">${code}</div><div class="sub">${Number(aaCounts[code]||0).toLocaleString()} hits</div>`;
    b.onclick = () => {
      selectedAA = code;
      document.getElementById('btnBackbone').classList.remove('active');
      document.querySelectorAll('.aa-btn').forEach(x=>x.classList.toggle('active', x.dataset.aa===code));
      if (code === 'GLY' && document.getElementById('partSel').value === 'sidechain') {
        document.getElementById('partSel').value = 'backbone';
      }
      loadLookup();
    };
    grid.appendChild(b);
    p1.add(new Option(code, code, code==='ARG', code==='ARG'));
    p2.add(new Option(code, code, code==='TYR', code==='TYR'));
    smR.add(new Option(code, code, code==='ARG', code==='ARG'));
  });
  loadLookup();
}

function selectBackbone() {
  selectedAA = 'BACKBONE';
  document.getElementById('btnBackbone').classList.add('active');
  document.querySelectorAll('.aa-btn').forEach(x=>x.classList.remove('active'));
  const ps = document.getElementById('partSel');
  if (ps.value === 'sidechain' || ps.value === 'all') ps.value = 'backbone';
  loadLookup();
}

function switchTab(t) {
  document.getElementById('viewSingle').classList.toggle('hidden', t!=='single');
  document.getElementById('viewPair').classList.toggle('hidden', t!=='pair');
  document.getElementById('viewPocket').classList.toggle('hidden', t!=='pocket');
  document.getElementById('viewSmiles').classList.toggle('hidden', t!=='smiles');
  document.getElementById('tabSingle').classList.toggle('active', t==='single');
  document.getElementById('tabPair').classList.toggle('active', t==='pair');
  document.getElementById('tabPocket').classList.toggle('active', t==='pocket');
  document.getElementById('tabSmiles').classList.toggle('active', t==='smiles');
  if (t==='pair') loadPair();
}

function exportSingleCsv() {
  if (!lastSingleRows.length) return;
  const cols = ['residue','part','interaction_type','frag_level','attachment_smiles','smiles','nr_count','pmi_score','enrichment_ratio','mw','clogp','tpsa','sa_score'];
  const lines = [cols.join(',')];
  for (const r of lastSingleRows) {
    lines.push(cols.map(c => `"${String(r[c] ?? '').replace(/"/g, '""')}"`).join(','));
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\\n')], { type: 'text/csv' }));
  a.download = `resfrag_${selectedAA}_fragments.csv`;
  a.click();
}

function exportSingleSdf() {
  const qs = new URLSearchParams({
    residue: selectedAA,
    part: document.getElementById('partSel').value,
    itype: document.getElementById('itypeSel').value,
    level: document.getElementById('levelSel').value,
    sort: document.getElementById('sortSel').value,
    min_clusters: document.getElementById('minCl').value,
    mw_max: document.getElementById('maxMw').value,
    medchem_clean: document.getElementById('chkCleanSingle').checked ? '1' : '0',
    top: 50
  });
  window.location.href = '/api/export-sdf?' + qs;
}

function presetSmiles(sm, res) {
  document.getElementById('smQuery').value = sm;
  document.getElementById('smRes').value = res;
  runSmilesProfile();
}

async function runSmilesProfile() {
  const sm = document.getElementById('smQuery').value.trim();
  const res = document.getElementById('smRes').value;
  const tan = document.getElementById('smTan').value || '0.45';
  const exBox = document.getElementById('smExplainBox');
  const isoBox = document.getElementById('smIsoCards');
  exBox.textContent = 'Querying 82,768-PDB atlas...';
  isoBox.innerHTML = '';

  const [exResp, isoResp] = await Promise.all([
    fetch('/api/explain?' + new URLSearchParams({ smiles: sm, top: 18 })),
    fetch('/api/isostere?' + new URLSearchParams({ smiles: sm, residue: res, max_tanimoto: tan, top: 12 })),
  ]);
  const exData = await exResp.json();
  const isoData = await isoResp.json();

  if (!exResp.ok) {
    exBox.textContent = `Error: ${exData.error || 'Invalid SMILES'}`;
  } else if (!exData.preferred_residues.length) {
    exBox.textContent = `No exact fragment match for ${exData.query_smiles} in dictionary. Try a core ring or functional motif.`;
  } else {
    exBox.innerHTML = `<div style="margin-bottom:8px;color:var(--teal);font-family:monospace;">Canonical: ${exData.query_smiles}</div>` +
      `<table style="width:100%;border-collapse:collapse;font-size:12px;">` +
      `<tr style="color:var(--muted);border-bottom:1px solid var(--border);text-align:left;"><th>Residue</th><th>Part</th><th>Interaction</th><th>Clusters</th><th>PMI</th><th>O/E</th></tr>` +
      exData.preferred_residues.map(r =>
        `<tr style="border-bottom:1px solid #1e293b;">` +
        `<td style="padding:4px 0;font-weight:700;color:var(--accent)">${r.residue}</td>` +
        `<td>${r.part}</td><td style="color:#f472b6">${r.interaction_type}</td>` +
        `<td>${r.nr_count}</td><td>${r.pmi_score>=0?'+':''}${r.pmi_score.toFixed(2)}</td><td>${r.enrichment_ratio.toFixed(1)}x</td></tr>`
      ).join('') + `</table>`;
  }

  if (isoResp.ok && isoData.replacements && isoData.replacements.length) {
    lastSingleRows = isoData.replacements;
    isoBox.innerHTML = isoData.replacements.map((r, idx) => `
      <div class="card">
        <div class="svg-wrap">
          <span class="badge">${r.interaction_type} · Sim ${r.tanimoto_to_query.toFixed(2)}</span>
          <img src="/api/svg?smiles=${encodeURIComponent(r.attachment_smiles)}" alt="${r.smiles}" />
        </div>
        <div class="body">
          <div class="smiles">${r.attachment_smiles}</div>
          <div class="metrics">
            <span class="chip hi">${r.nr_count} cl</span>
            <span class="chip">PMI ${r.pmi_score>=0?'+':''}${r.pmi_score.toFixed(2)}</span>
            <span class="chip">TPSA ${Math.round(r.tpsa)}</span>
            <span class="chip">cLogP ${r.clogp.toFixed(1)}</span>
          </div>
          <div class="card-actions">
            <button class="btn-sm" onclick="openSingle3D(${idx})">3D Interaction</button>
          </div>
        </div>
      </div>`).join('');
  } else {
    isoBox.innerHTML = '<div style="color:var(--muted)">No bioisostere replacements found for these filters.</div>';
  }
}

let pocketResult = null;
let selectedSeedIdx = 0;

function presetPocket(pdb, lig) {
  document.getElementById('pkPdbId').value = pdb;
  document.getElementById('pkLig').value = lig || '';
  document.getElementById('pkCenter').value = '';
  document.getElementById('pkFile').value = '';
  runPocketSeeder();
}

async function runPocketSeeder() {
  const statusEl = document.getElementById('pkStatus');
  const fileInput = document.getElementById('pkFile');
  const payload = {
    pdb_id: document.getElementById('pkPdbId').value.trim(),
    ligand_ccd: document.getElementById('pkLig').value.trim(),
    center: document.getElementById('pkCenter').value.trim(),
    max_placed: Number(document.getElementById('pkMax').value || 25),
    medchem_clean: document.getElementById('pkClean').checked,
  };
  if (fileInput.files && fileInput.files.length > 0) {
    const f = fileInput.files[0];
    payload.filename = f.name;
    payload.structure_content = await f.text();
    payload.pdb_id = '';
  }
  statusEl.textContent = `Analyzing pocket & projecting clash-free 3D fragments from 82,768-PDB atlas...`;
  document.getElementById('btnDlSdf').disabled = true;
  document.getElementById('pkSeedList').innerHTML = '';

  const resp = await fetch('/api/pocket-seed', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    statusEl.textContent = `Error: ${data.error || resp.statusText}`;
    return;
  }
  pocketResult = data;
  selectedSeedIdx = 0;
  document.getElementById('btnDlSdf').disabled = !data.sdf_text;
  const hsText = (data.hotspots || []).map(h => `${h.label}(${h.placed_count})`).join(', ');
  statusEl.textContent =
    `${data.target_name} | Ref: ${data.reference_ligand || 'custom'} | Placed ${data.placed_count} clash-free 3D fragments across hotspots: ${hsText}`;
  renderPocketSeedList();
  renderPocket3D();
}

function renderPocketSeedList() {
  const box = document.getElementById('pkSeedList');
  if (!pocketResult || !pocketResult.placed_fragments.length) {
    box.innerHTML = '<div style="color:var(--muted)">No clash-free fragments placed. Try unchecking Oral MedChem Clean or enlarging pocket radius.</div>';
    return;
  }
  box.innerHTML = pocketResult.placed_fragments.map((pf, idx) => `
    <div class="seed-item${idx===selectedSeedIdx?' active':''}" onclick="selectPocketSeed(${idx})">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <strong style="color:var(--accent)">#${idx+1} ${pf.anchor_label} · <span style="color:#f472b6">${pf.interaction_type}</span></strong>
        <span class="chip hi">${pf.nr_clusters} cl · PMI ${pf.pmi_score>=0?'+':''}${pf.pmi_score.toFixed(2)}</span>
      </div>
      <div class="smiles" style="margin-bottom:5px;">${pf.attachment_smiles}</div>
      <div class="metrics">
        <span class="chip">Open [*] ${pf.open_exit_vectors}/${pf.total_exit_vectors}</span>
        <span class="chip">Wall ${pf.min_protein_dist} A</span>
        <span class="chip">MW ${Math.round(pf.mw)}</span>
        <span class="chip">cLogP ${pf.clogp.toFixed(1)}</span>
        <span class="chip">${pf.exemplar_pdb}:${pf.exemplar_ccd}</span>
      </div>
    </div>`).join('');
}

function selectPocketSeed(idx) {
  selectedSeedIdx = idx;
  renderPocketSeedList();
  renderPocket3D();
}

function renderPocket3D() {
  const vEl = document.getElementById('pocketViewer3d');
  vEl.innerHTML = '';
  if (!pocketResult || !window.$3Dmol) return;
  const viewer = $3Dmol.createViewer(vEl, { backgroundColor: '#0b1220' });
  const showRef = document.getElementById('pkShowRef').checked;
  const showAll = document.getElementById('pkShowAll').checked;

  // 1. Pocket context (subtle gray)
  if (pocketResult.pocket_pdb) {
    const mP = viewer.addModel(pocketResult.pocket_pdb, 'pdb');
    mP.setStyle({}, { stick: { radius: 0.08, colorscheme: 'grayCarbon', opacity: 0.35 }, line: { color: '#475569', opacity: 0.45 } });
  }
  // 2. Highlighted hotspot residues (cyan sticks)
  const focusModels = [];
  if (pocketResult.hotspot_pdb) {
    const mH = viewer.addModel(pocketResult.hotspot_pdb, 'pdb');
    mH.setStyle({}, { stick: { radius: 0.16, colorscheme: 'cyanCarbon', opacity: 0.85 } });
    focusModels.push(mH);
  }
  // 3. Optional native reference ligand (translucent white/gray overlay for validation)
  if (showRef && pocketResult.reference_ligand_pdb) {
    const mRef = viewer.addModel(pocketResult.reference_ligand_pdb, 'pdb');
    mRef.setStyle({}, { stick: { radius: 0.14, colorscheme: 'whiteCarbon', opacity: 0.45 } });
    focusModels.push(mRef);
  }
  // 4. Placed 3D ResFrag fragments
  const frags = pocketResult.placed_fragments || [];
  frags.forEach((pf, idx) => {
    const isSel = idx === selectedSeedIdx;
    if (!showAll && !isSel) return;
    const mF = viewer.addModel(pf.mol_block, 'sdf');
    if (isSel) {
      mF.setStyle({}, { stick: { radius: 0.25, colorscheme: 'greenCarbon' }, sphere: { scale: 0.23, colorscheme: 'greenCarbon' } });
      focusModels.push(mF);
    } else {
      mF.setStyle({}, { stick: { radius: 0.12, colorscheme: 'yellowCarbon', opacity: 0.55 } });
    }
  });

  viewer.resize();
  try {
    viewer.zoomTo({ model: focusModels.length ? focusModels : undefined });
    viewer.zoom(0.85);
  } catch (e) {
    viewer.zoomTo();
  }
  viewer.render();
}

function downloadPocketSdf() {
  if (!pocketResult || !pocketResult.sdf_text) return;
  const blob = new Blob([pocketResult.sdf_text], { type: 'chemical/x-mdl-sdfile' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${pocketResult.target_name || 'pocket'}_resfrag_3d_seeds.sdf`;
  a.click();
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
    medchem_clean: document.getElementById('chkCleanSingle').checked ? '1' : '0',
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
    const partTag = r.part === 'sidechain' ? '' : `${r.part} · `;
    return `<div class="card">
      <div class="svg-wrap">
        <span class="badge">${partTag}${r.interaction_type}</span>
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
    res_name: (ex.residue && ex.residue !== 'BACKBONE') ? ex.residue : (ctx.residue !== 'BACKBONE' ? ctx.residue : ''),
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
        medchem_clean = q.get("medchem_clean", "0") in ("1", "true", "True")
        top_k = min(100, int(q.get("top", "24") or "24"))
        rows = eng.lookup_residue_fragments(
            residue=residue,
            part=part,
            interaction_types=[itype] if itype else None,
            frag_level=level,
            sort_by=sort_by,
            min_nr_clusters=min_cl,
            mw_max=mw_max,
            top_k=top_k * 3 if medchem_clean else top_k,
        )
        if medchem_clean:
            rows = [r for r in rows if is_medchem_clean(r["smiles"])][:top_k]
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

    async def api_pocket_seed(req: Request) -> JSONResponse:
        try:
            body = await req.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

        pdb_id = (body.get("pdb_id") or "").strip() or None
        lig_ccd = (body.get("ligand_ccd") or "").strip() or None
        center_s = (body.get("center") or "").strip()
        center_tup = None
        if center_s:
            try:
                pts = [float(x.strip()) for x in center_s.split(",")]
                if len(pts) == 3:
                    center_tup = (pts[0], pts[1], pts[2])
            except ValueError:
                return JSONResponse({"error": "center must be 'x,y,z'"}, status_code=400)
        max_placed = min(80, max(5, int(body.get("max_placed") or 25)))
        medchem_clean = bool(body.get("medchem_clean", True))
        struct_content = body.get("structure_content")
        filename = (body.get("filename") or "upload.pdb").strip()

        tmp_path: Path | None = None
        try:
            if struct_content:
                suffix = Path(filename).suffix or ".pdb"
                with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8") as tf:
                    tf.write(struct_content)
                    tmp_path = Path(tf.name)
            result = analyze_and_seed_pocket(
                db_path=db_p,
                structure_path=tmp_path,
                pdb_id=None if tmp_path else pdb_id,
                ligand_ccd=lig_ccd,
                center=center_tup,
                max_total_placed=max_placed,
                medchem_clean=medchem_clean,
                mmcif_cache_dir=mmcif_p,
            )
            return JSONResponse(result)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    async def api_explain(req: Request) -> JSONResponse:
        sm = req.query_params.get("smiles", "").strip()
        top_k = min(50, int(req.query_params.get("top", "15") or "15"))
        try:
            return JSONResponse(eng.explain_fragment_preference(smiles=sm, top_k=top_k))
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_isostere(req: Request) -> JSONResponse:
        q = req.query_params
        sm = q.get("smiles", "").strip()
        res = q.get("residue", "ARG").strip()
        max_tan = float(q.get("max_tanimoto", "0.45") or "0.45")
        top_k = min(30, int(q.get("top", "12") or "12"))
        try:
            return JSONResponse(
                eng.find_interaction_bioisosteres(
                    query_smiles=sm, residue=res, max_tanimoto=max_tan, min_nr_clusters=2, top_k=top_k
                )
            )
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_export_sdf(req: Request) -> Response:
        from rdkit.Chem import AllChem

        q = req.query_params
        residue = q.get("residue", "ASP")
        part = q.get("part", "sidechain")
        itype = q.get("itype", "").strip()
        level = q.get("level", "building_block")
        sort_by = q.get("sort", "balanced")
        min_cl = int(q.get("min_clusters", "1") or "1")
        mw_max_s = q.get("mw_max", "").strip()
        mw_max = float(mw_max_s) if mw_max_s else None
        medchem_clean = q.get("medchem_clean", "0") in ("1", "true", "True")
        top_k = min(100, int(q.get("top", "50") or "50"))
        rows = eng.lookup_residue_fragments(
            residue=residue, part=part, interaction_types=[itype] if itype else None,
            frag_level=level, sort_by=sort_by, min_nr_clusters=min_cl, mw_max=mw_max,
            top_k=top_k * 3 if medchem_clean else top_k, include_exemplars=1,
        )
        if medchem_clean:
            rows = [r for r in rows if is_medchem_clean(r["smiles"])][:top_k]

        chunks: list[str] = []
        for r in rows:
            m = Chem.MolFromSmiles(r["attachment_smiles"]) or Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            AllChem.Compute2DCoords(m)
            m.SetProp("_Name", f"{r['residue']}_{r['frag_id'][:8]}")
            try:
                mb = Chem.MolToMolBlock(m, kekulize=False)
            except Exception:
                continue
            ex = r["exemplars"][0] if r.get("exemplars") else {}
            props = (
                f"> <ATTACHMENT_SMILES>\n{r['attachment_smiles']}\n\n"
                f"> <INTERACTION_TYPE>\n{r['interaction_type']}\n\n"
                f"> <NR_CLUSTERS>\n{r['nr_count']}\n\n"
                f"> <PMI_SCORE>\n{r['pmi_score']}\n\n"
                f"> <MW>\n{r['mw']}\n\n"
                f"> <CLOGP>\n{r['clogp']}\n\n"
                f"> <EXEMPLAR>\n{ex.get('pdb_id','')}:{ex.get('ligand_ccd','')}\n\n$$$$\n"
            )
            chunks.append(mb.rstrip() + "\n" + props)
        return Response(
            content="".join(chunks),
            media_type="chemical/x-mdl-sdfile",
            headers={"Content-Disposition": f'attachment; filename="resfrag_{residue.upper()}.sdf"'},
        )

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
            Route("/api/pocket-seed", api_pocket_seed, methods=["POST"]),
            Route("/api/explain", api_explain),
            Route("/api/isostere", api_isostere),
            Route("/api/export-sdf", api_export_sdf),
            Route("/api/svg", api_svg),
        ]
    )
