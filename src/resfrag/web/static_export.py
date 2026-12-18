"""Export ResFrag Atlas SQLite DB to a 100% serverless static site for GitHub Pages.

Architecture of exported `docs/` site:
  - `docs/.nojekyll`: bypasses Jekyll on GitHub Pages
  - `docs/index.html`: standalone SPA using RDKit.js (WASM) for client-side highlighted 2D SVGs
    and 3Dmol.js fetching real `.cif` structures directly from `files.rcsb.org` (CORS-enabled)
  - `docs/data/overview.json`: full-RCSB metadata & per-amino-acid hit counts
  - `docs/data/aa/{RES}.json`: sharded per-amino-acid fragment stats + top-3 PDB exemplars
  - `docs/data/pairs/{RES1}.json`: sharded dual-residue bridging fragment stats
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from resfrag.data.amino_acids import STANDARD_20_AAS
from resfrag.query.engine import ResFragQueryEngine

logger = logging.getLogger(__name__)


_STATIC_INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ResFrag Atlas — RCSB PDB Residue-Fragment Dictionary</title>
<script src="https://3Dmol.org/build/3Dmol-min.js"></script>
<script src="https://unpkg.com/@rdkit/rdkit/dist/RDKit_minimal.js"></script>
<style>
  :root {
    --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f1f5f9;
    --accent:#38bdf8; --coral:#fb923c; --teal:#2dd4bf; --border:#334155;
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; }
  header h1 { margin:0; font-size:20px; letter-spacing:0.3px; }
  header .meta { font-size:13px; color:var(--muted); margin-top:2px; }
  .tabs { display:flex; gap:8px; align-items:center; }
  .tab { background:var(--card); border:1px solid var(--border); color:var(--text); padding:7px 14px; border-radius:8px; cursor:pointer; font-size:13px; text-decoration:none; }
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
  .bb-bar { display:flex; align-items:center; gap:10px; margin-bottom:12px; flex-wrap:wrap; }
  .bb-btn { background:linear-gradient(135deg,#1e293b,#0f2937); border:1px solid #2dd4bf; border-radius:8px; padding:8px 14px; cursor:pointer; color:var(--text); display:flex; align-items:center; gap:10px; font-size:13px; transition:.15s; }
  .bb-btn:hover { transform:translateY(-1px); box-shadow:0 0 0 2px rgba(45,212,191,.3); }
  .bb-btn.active { border-color:var(--accent); box-shadow:0 0 0 2px rgba(56,189,248,.45); }
  .controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:var(--card); padding:12px 14px; border-radius:10px; border:1px solid var(--border); margin-bottom:18px; }
  .controls label { font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px; }
  .controls select, .controls input { background:#0f172a; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fill, minmax(280px, 1fr)); gap:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }
  .card .svg-wrap { background:#fff; min-height:175px; display:flex; justify-content:center; align-items:center; padding:6px; position:relative; }
  .card .svg-wrap svg { max-width:100%; height:auto; }
  .card .badge { position:absolute; top:6px; left:6px; background:#0f172a; color:#fff; font-size:11px; padding:2px 7px; border-radius:99px; opacity:.9; }
  .card .body { padding:10px 12px; font-size:12px; display:flex; flex-direction:column; gap:6px; }
  .smiles { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11px; color:var(--teal); word-break:break-all; }
  .metrics { display:flex; flex-wrap:wrap; gap:6px; }
  .chip { background:#0f172a; border:1px solid var(--border); padding:2px 7px; border-radius:6px; font-size:11px; }
  .chip.hi { border-color:var(--coral); color:var(--coral); }
  .card-actions { display:flex; justify-content:space-between; align-items:center; margin-top:4px; gap:6px; }
  .btn-sm { background:#0f172a; color:var(--accent); border:1px solid var(--border); padding:4px 9px; border-radius:6px; cursor:pointer; font-size:11px; text-decoration:none; }
  .btn-sm:hover { border-color:var(--accent); }
  .legend { font-size:12px; color:var(--muted); margin-bottom:10px; display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; }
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
    <h1>ResFrag Atlas <span style="color:var(--accent);font-weight:400;font-size:14px;">Full-RCSB PDB Residue-Fragment Dictionary</span></h1>
    <div class="meta" id="dbMeta">Loading full-RCSB atlas...</div>
  </div>
  <div class="tabs">
    <button class="tab active" id="tabSingle" onclick="switchTab('single')">20-AA Dictionary</button>
    <button class="tab" id="tabPair" onclick="switchTab('pair')">Dual-Residue Bridges</button>
    <a class="tab" target="_blank" href="https://github.com/yangsong0626/resfrag-atlas">GitHub</a>
  </div>
</header>

<main>
  <section id="viewSingle">
    <div class="bb-bar">
      <button class="bb-btn" id="btnBackbone" onclick="selectBackbone()">
        <strong style="color:#2dd4bf">BACKBONE (N–H / C=O)</strong>
        <span id="bbHitsSub" style="font-size:11px;color:var(--muted)">All 20 AAs pooled</span>
      </button>
      <span style="font-size:12px;color:var(--muted)">Universal peptide-backbone / hinge binders, or select any amino acid below (sidechain + backbone):</span>
    </div>
    <div class="aa-grid" id="aaGrid"></div>
    <div class="controls">
      <label>Part
        <select id="partSel" onchange="renderSingleCards()">
          <option value="all" selected>All (Sidechain + Backbone)</option>
          <option value="sidechain">Sidechain Only</option>
          <option value="backbone">Backbone (N + O)</option>
          <option value="backbone_N">Backbone N (HBD → Lig HBA)</option>
          <option value="backbone_O">Backbone O (HBA → Lig HBD/XB)</option>
        </select>
      </label>
      <label>Interaction
        <select id="itypeSel" onchange="renderSingleCards()">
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
        <select id="levelSel" onchange="renderSingleCards()">
          <option value="building_block" selected>Building Block ([*] exit)</option>
          <option value="motif">Functional Motif</option>
          <option value="ring_core">Ring Core</option>
        </select>
      </label>
      <label>Sort By
        <select id="sortSel" onchange="renderSingleCards()">
          <option value="balanced" selected>Balanced (Support + PMI)</option>
          <option value="pmi">Specificity (PMI)</option>
          <option value="frequency">Cluster Frequency</option>
        </select>
      </label>
      <label>Min Clusters
        <input id="minCl" type="number" value="5" min="1" max="500" style="width:76px" onchange="renderSingleCards()" />
      </label>
      <label>Max MW
        <input id="maxMw" type="number" value="300" min="50" max="900" style="width:82px" onchange="renderSingleCards()" />
      </label>
      <label>Top K
        <select id="topKSel" onchange="renderSingleCards()">
          <option value="24">24</option>
          <option value="48" selected>48</option>
          <option value="96">96</option>
        </select>
      </label>
      <label style="flex-direction:row;align-items:center;gap:6px;margin-top:14px;color:var(--text);">
        <input type="checkbox" id="chkCleanSingle" onchange="renderSingleCards()" /> Oral MedChem Clean
      </label>
      <button class="btn-sm" style="margin-top:14px" onclick="exportSingleCsv()">Export CSV</button>
    </div>
    <div class="legend">
      <div><span class="dot-coral"></span>Interacting atoms highlighted &nbsp;|&nbsp; <span class="dot-teal"></span><code>[*]</code> Synthetic exit vectors</div>
      <div id="rdkitStatus" style="color:var(--accent)">Initializing RDKit.js 2D engine...</div>
    </div>
    <div class="cards" id="cardsSingle"></div>
  </section>

  <section id="viewPair" class="hidden">
    <div class="controls">
      <label>Residue 1 <select id="pairR1" onchange="loadAndRenderPair()"></select></label>
      <label>Residue 2 <select id="pairR2" onchange="renderPairCards()"></select></label>
      <label>Min Clusters <input id="pairMinCl" type="number" value="3" min="1" style="width:76px" onchange="renderPairCards()" /></label>
      <button class="tab active" onclick="loadAndRenderPair()">Search Bridges</button>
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
        <label><input type="checkbox" id="chkLabels" checked onchange="renderCurrent3D()" /> Distance Labels</label>
      </div>
    </div>
    <div id="viewer3d"></div>
    <div class="legend3d">
      <span><span class="sw" style="background:#38bdf8"></span>Target Amino Acid</span>
      <span><span class="sw" style="background:#10b981"></span>Crystal Ligand / Fragment</span>
      <span><span class="sw" style="background:#475569"></span>Pocket Context (5.5 A)</span>
      <span><span class="sw" style="background:#facc15"></span>H-Bond / <span class="sw" style="background:#f472b6"></span>Salt Bridge / <span class="sw" style="background:#c084fc"></span>Pi / <span class="sw" style="background:#22d3ee"></span>Halogen</span>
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

const AA_ROLES = {
  ASP: { neg:['OD1','OD2'], hba:['OD1','OD2'], hyd:['CB'] },
  GLU: { neg:['OE1','OE2'], hba:['OE1','OE2'], hyd:['CB','CG'] },
  ARG: { pos:['NH1','NH2','NE','CZ'], hbd:['NH1','NH2','NE'], hyd:['CB','CG','CD'] },
  LYS: { pos:['NZ'], hbd:['NZ'], hyd:['CB','CG','CD','CE'] },
  HIS: { pos:['ND1','NE2'], hbd:['ND1','NE2'], hba:['ND1','NE2'], ring:['CG','ND1','CE1','NE2','CD2'] },
  PHE: { ring:['CG','CD1','CE1','CZ','CE2','CD2'], hyd:['CB','CG','CD1','CD2','CE1','CE2','CZ'] },
  TYR: { hbd:['OH'], hba:['OH'], ring:['CG','CD1','CE1','CZ','CE2','CD2'], hyd:['CB','CG','CD1','CD2','CE1','CE2'] },
  TRP: { hbd:['NE1'], ring:['CG','CD1','NE1','CE2','CD2','CZ2','CH2','CZ3','CE3'], hyd:['CB','CG','CD1','CD2','CE2','CE3','CZ2','CZ3','CH2'] },
  SER: { hbd:['OG'], hba:['OG'], hyd:['CB'] },
  THR: { hbd:['OG1'], hba:['OG1'], hyd:['CB','CG2'] },
  ASN: { hbd:['ND2'], hba:['OD1'], hyd:['CB'] },
  GLN: { hbd:['NE2'], hba:['OE1'], hyd:['CB','CG'] },
  CYS: { hbd:['SG'], hba:['SG'], sulfur:['SG'], hyd:['CB'] },
  MET: { hba:['SD'], sulfur:['SD'], hyd:['CB','CG','CE'] },
  ALA: { hyd:['CB'] }, VAL: { hyd:['CB','CG1','CG2'] },
  LEU: { hyd:['CB','CG','CD1','CD2'] }, ILE: { hyd:['CB','CG1','CG2','CD1'] },
  PRO: { hyd:['CB','CG','CD'] }, GLY: { hyd:['CA'] }
};

const ITYPE_COLOR = {
  HBD:'#facc15', HBA:'#facc15',
  SaltBridge_Pos:'#f472b6', SaltBridge_Neg:'#f472b6',
  PiStacking_Parallel:'#c084fc', PiStacking_TShaped:'#c084fc',
  CationPi_LigCation:'#a78bfa', CationPi_ResCation:'#a78bfa',
  HalogenBond:'#22d3ee', SulfurPi:'#fbbf24', Hydrophobic:'#fb923c'
};

let RDKitMod = null;
const svgCache = new Map();
const aaDataCache = new Map();
const pairDataCache = new Map();
const cifTextCache = new Map();

let selectedAA = 'ASP';
let lastSingleRows = [];
let lastPairRows = [];
let currentExemplars = [];
let currentCtx = null;
let currentCifText = null;
let currentCcdText = null;
const ccdTextCache = new Map();

// Initialize RDKit.js WASM asynchronously
if (window.initRDKitModule) {
  window.initRDKitModule().then(mod => {
    RDKitMod = mod;
    const st = document.getElementById('rdkitStatus');
    st.textContent = 'RDKit.js 2D engine ready';
    setTimeout(() => { st.style.display = 'none'; }, 1800);
    // Re-render visible cards once WASM finishes initializing
    renderSingleCards();
    if (!document.getElementById('viewPair').classList.contains('hidden')) renderPairCards();
  }).catch(() => {
    document.getElementById('rdkitStatus').textContent = 'RDKit.js unavailable — displaying SMILES';
  });
}

function renderHighlightedSVG(smiles, contactIdxs) {
  const key = smiles + '|' + (contactIdxs || []).join(',');
  if (svgCache.has(key)) return svgCache.get(key);
  if (!RDKitMod) {
    return `<div style="padding:16px;color:#334155;font-size:12px;font-family:monospace;text-align:center;">${smiles}</div>`;
  }
  let mol = null;
  try {
    mol = RDKitMod.get_mol(smiles);
    if (!mol || !mol.is_valid()) {
      return `<div style="padding:16px;color:#334155;font-size:12px;">${smiles}</div>`;
    }
    const qjson = JSON.parse(mol.get_json());
    const atomsArr = ((qjson.molecules || [])[0] || {}).atoms || [];
    const hlAtoms = [];
    const hlColors = {};
    for (const idx of (contactIdxs || [])) {
      if (Number.isInteger(idx) && idx >= 0 && idx < atomsArr.length) {
        hlAtoms.push(idx);
        hlColors[idx] = [0.98, 0.72, 0.52];
      }
    }
    // Highlight [*] dummy exit vectors (atomic num 0 / symbol '*' or 'R') in soft teal
    atomsArr.forEach((a, idx) => {
      if (!a.z || a.z === 0) {
        if (!hlColors[idx]) hlAtoms.push(idx);
        hlColors[idx] = [0.55, 0.88, 0.85];
      }
    });
    const details = JSON.stringify({
      width: 260,
      height: 165,
      clearBackground: true,
      bondLineWidth: 1.6,
      atoms: hlAtoms,
      highlightAtomColors: hlColors
    });
    const svg = mol.get_svg_with_highlights(details);
    svgCache.set(key, svg);
    return svg;
  } catch (e) {
    return `<div style="padding:16px;color:#334155;font-size:12px;">${smiles}</div>`;
  } finally {
    if (mol) mol.delete();
  }
}

async function init() {
  const ov = await (await fetch('./data/overview.json')).json();
  const m = ov.metadata || {};
  document.getElementById('dbMeta').textContent =
    `PDBs: ${Number(m.unique_pdbs||0).toLocaleString()} | 30% Clusters: ${Number(m.unique_clusters||0).toLocaleString()} | Fragments: ${Number(m.unique_fragments||0).toLocaleString()} | Dual-Residue Bridges: ${Number(m.pair_buckets||0).toLocaleString()}`;

  const aaCounts = {};
  for (const r of (ov.amino_acids || [])) aaCounts[r.residue] = r.druglike_cluster_hits;
  const bbSum = ov.backbone_summary || {};
  document.getElementById('bbHitsSub').textContent =
    `${Number(bbSum.druglike_cluster_hits||0).toLocaleString()} hits · ${Number(bbSum.unique_building_blocks||0).toLocaleString()} fragments`;

  const grid = document.getElementById('aaGrid');
  const p1 = document.getElementById('pairR1');
  const p2 = document.getElementById('pairR2');
  AAS.forEach(([code, cat]) => {
    const b = document.createElement('button');
    b.className = `aa-btn cat-${cat}` + (code === selectedAA ? ' active' : '');
    b.dataset.aa = code;
    b.innerHTML = `<div class="code">${code}</div><div class="sub">${Number(aaCounts[code]||0).toLocaleString()} hits</div>`;
    b.onclick = () => {
      selectedAA = code;
      document.getElementById('btnBackbone').classList.remove('active');
      document.querySelectorAll('.aa-btn').forEach(x => x.classList.toggle('active', x.dataset.aa === code));
      if (code === 'GLY' && document.getElementById('partSel').value === 'sidechain') {
        document.getElementById('partSel').value = 'backbone';
      }
      loadAndRenderAA(code);
    };
    grid.appendChild(b);
    p1.add(new Option(code, code, code === 'ARG', code === 'ARG'));
    p2.add(new Option(code, code, code === 'TYR', code === 'TYR'));
  });
  await loadAndRenderAA(selectedAA);
}

function selectBackbone() {
  selectedAA = 'BACKBONE';
  document.getElementById('btnBackbone').classList.add('active');
  document.querySelectorAll('.aa-btn').forEach(x => x.classList.remove('active'));
  const ps = document.getElementById('partSel');
  if (ps.value === 'sidechain' || ps.value === 'all') ps.value = 'backbone';
  loadAndRenderAA('BACKBONE');
}

async function getAAData(aa) {
  if (!aaDataCache.has(aa)) {
    const data = await (await fetch(`./data/aa/${aa}.json`)).json();
    aaDataCache.set(aa, data);
  }
  return aaDataCache.get(aa);
}

async function loadAndRenderAA(aa) {
  await getAAData(aa);
  renderSingleCards();
}

function isClientMedchemClean(sm) {
  if (!sm) return false;
  if (/P\(=O\)|\[N\+\]\(C\)\(C\)/.test(sm)) return false;
  const ohCount = (sm.match(/\(O\)|CO\b/g) || []).length;
  if (ohCount >= 3 && /C1O/.test(sm)) return false;
  return true;
}

function exportSingleCsv() {
  if (!lastSingleRows.length) return;
  const cols = ['part','interaction_type','frag_level','attachment_smiles','smiles','nr_count','pmi_score','enrichment_ratio','mw','clogp','tpsa','sa_score'];
  const lines = [cols.join(',')];
  for (const r of lastSingleRows) {
    lines.push(cols.map(c => `"${String(r[c] ?? '').replace(/"/g, '""')}"`).join(','));
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
  a.download = `resfrag_${selectedAA}_fragments.csv`;
  a.click();
}

function renderSingleCards() {
  const raw = aaDataCache.get(selectedAA) || [];
  const part = document.getElementById('partSel').value;
  const itype = document.getElementById('itypeSel').value;
  const level = document.getElementById('levelSel').value;
  const sortBy = document.getElementById('sortSel').value;
  const minCl = Number(document.getElementById('minCl').value || 1);
  const maxMw = Number(document.getElementById('maxMw').value || 9999);
  const cleanOnly = document.getElementById('chkCleanSingle').checked;
  const topK = Number(document.getElementById('topKSel').value || 48);

  let rows = raw.filter(r =>
    (part === 'all' || (part === 'backbone' ? (r.part === 'backbone_N' || r.part === 'backbone_O') : r.part === part)) &&
    r.frag_level === level &&
    (!itype || r.interaction_type === itype) &&
    r.nr_count >= minCl &&
    r.mw <= maxMw &&
    (!cleanOnly || isClientMedchemClean(r.smiles))
  );

  rows.sort((a, b) => {
    if (sortBy === 'pmi') return (b.pmi_score - a.pmi_score) || (b.nr_count - a.nr_count);
    if (sortBy === 'frequency') return (b.nr_count - a.nr_count) || (b.pmi_score - a.pmi_score);
    return (b.balanced_score - a.balanced_score) || (b.nr_count - a.nr_count);
  });
  rows = rows.slice(0, topK);
  lastSingleRows = rows;

  const box = document.getElementById('cardsSingle');
  if (!rows.length) {
    box.innerHTML = '<div style="color:var(--muted)">No matching fragments for these filters. Try lowering Min Clusters.</div>';
    return;
  }

  box.innerHTML = rows.map((r, idx) => {
    const svg = renderHighlightedSVG(r.attachment_smiles, r.contact_atom_idxs);
    const ex = (r.exemplars || [])[0];
    const exLink = ex
      ? `<a class="btn-sm" target="_blank" href="https://www.rcsb.org/structure/${ex.pdb_id}">${ex.pdb_id}:${ex.ligand_ccd} (${Number(ex.resolution||0).toFixed(2)}A)</a>`
      : '';
    const partTag = r.part === 'sidechain' ? '' : `${r.part} · `;
    return `<div class="card">
      <div class="svg-wrap">
        <span class="badge">${partTag}${r.interaction_type}</span>
        ${svg}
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
          ${ex ? `<button class="btn-sm" onclick="openSingle3D(${idx})">3D Interaction</button>` : ''}
        </div>
      </div>
    </div>`;
  }).join('');
}

function switchTab(t) {
  document.getElementById('viewSingle').classList.toggle('hidden', t !== 'single');
  document.getElementById('viewPair').classList.toggle('hidden', t !== 'pair');
  document.getElementById('tabSingle').classList.toggle('active', t === 'single');
  document.getElementById('tabPair').classList.toggle('active', t === 'pair');
  if (t === 'pair') loadAndRenderPair();
}

async function loadAndRenderPair() {
  const r1 = document.getElementById('pairR1').value;
  if (!pairDataCache.has(r1)) {
    const data = await (await fetch(`./data/pairs/${r1}.json`)).json();
    pairDataCache.set(r1, data);
  }
  renderPairCards();
}

function renderPairCards() {
  const r1 = document.getElementById('pairR1').value;
  const r2 = document.getElementById('pairR2').value;
  const minCl = Number(document.getElementById('pairMinCl').value || 1);
  const all = pairDataCache.get(r1) || [];
  const rows = all.filter(r =>
    ((r.res1 === r1 && r.res2 === r2) || (r.res1 === r2 && r.res2 === r1)) &&
    r.nr_count >= minCl
  ).slice(0, 48);
  lastPairRows = rows;

  const box = document.getElementById('cardsPair');
  if (!rows.length) {
    box.innerHTML = '<div style="color:var(--muted)">No bridging fragments found for this residue pair at current Min Clusters.</div>';
    return;
  }
  box.innerHTML = rows.map((r, idx) => {
    const svg = renderHighlightedSVG(r.attachment_smiles, []);
    return `<div class="card">
      <div class="svg-wrap">
        <span class="badge">${r.res1}(${r.itype1}) + ${r.res2}(${r.itype2})</span>
        ${svg}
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
          ${r.exemplar_pdb ? `<button class="btn-sm" onclick="openPair3D(${idx})">3D Interaction</button>` : ''}
        </div>
      </div>
    </div>`;
  }).join('');
}

function dist3(a, b) {
  const dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
  return Math.sqrt(dx*dx + dy*dy + dz*dz);
}

async function openSingle3D(idx) {
  const r = lastSingleRows[idx];
  if (!r || !r.exemplars || !r.exemplars.length) return;
  currentCtx = {
    residue: selectedAA, part: r.part, itype: r.interaction_type,
    smiles: r.smiles, attachment_smiles: r.attachment_smiles,
    exemplars: r.exemplars
  };
  currentExemplars = r.exemplars;
  document.getElementById('modalBg').style.display = 'flex';
  document.getElementById('exPills').innerHTML = currentExemplars.map((ex, i) =>
    `<button class="ex-pill${i===0?' active':''}" onclick="loadExemplarCif(${i})">${ex.pdb_id}:${ex.ligand_ccd} (${Number(ex.resolution||0).toFixed(2)} A)</button>`
  ).join('');
  await loadExemplarCif(0);
}

async function openPair3D(idx) {
  const r = lastPairRows[idx];
  if (!r || !r.exemplar_pdb) return;
  const ex = {
    pdb_id: r.exemplar_pdb,
    chain_id: '',
    res_seq: 0,
    ligand_ccd: r.exemplar_ccd,
    resolution: r.median_resolution
  };
  currentCtx = {
    residue: r.res1, part: r.part1, itype: r.itype1,
    res2: r.res2, part2: r.part2, itype2: r.itype2,
    smiles: r.smiles, attachment_smiles: r.attachment_smiles,
    exemplars: [ex]
  };
  currentExemplars = [ex];
  document.getElementById('modalBg').style.display = 'flex';
  document.getElementById('exPills').innerHTML =
    `<button class="ex-pill active">${ex.pdb_id}:${ex.ligand_ccd}${ex.resolution ? ' (' + Number(ex.resolution).toFixed(2) + ' A)' : ''}</button>`;
  await loadExemplarCif(0);
}

// Tokenize a single mmCIF data row (handles single/double quoted tokens)
function tokenizeCifLine(line) {
  const out = [];
  const re = /'([^']*)'|"([^"]*)"|(\S+)/g;
  let m;
  while ((m = re.exec(line)) !== null) {
    out.push(m[1] !== undefined ? m[1] : (m[2] !== undefined ? m[2] : m[3]));
  }
  return out;
}

// Parse _atom_site directly using exact auth_asym_id & auth_seq_id (matches gemmi 100%!)
function parseMmCifAtoms(cifText) {
  const lines = cifText.split(/\r?\n/);
  let i = 0, n = lines.length;
  const cols = [];
  while (i < n) {
    if (lines[i].trim() === 'loop_') {
      let j = i + 1;
      const tmpCols = [];
      while (j < n && lines[j].trim().startsWith('_')) {
        tmpCols.push(lines[j].trim());
        j++;
      }
      if (tmpCols.length > 0 && tmpCols[0].startsWith('_atom_site.')) {
        for (const c of tmpCols) cols.push(c.slice('_atom_site.'.length));
        i = j;
        break;
      }
    }
    i++;
  }
  if (!cols.length) return [];

  const idxGroup = cols.indexOf('group_PDB');
  const idxElem = cols.indexOf('type_symbol');
  const idxLabelAtom = cols.indexOf('label_atom_id');
  const idxAuthAtom = cols.indexOf('auth_atom_id');
  const idxAlt = cols.indexOf('label_alt_id');
  const idxAuthComp = cols.indexOf('auth_comp_id');
  const idxLabelComp = cols.indexOf('label_comp_id');
  const idxAuthAsym = cols.indexOf('auth_asym_id');
  const idxLabelAsym = cols.indexOf('label_asym_id');
  const idxAuthSeq = cols.indexOf('auth_seq_id');
  const idxLabelSeq = cols.indexOf('label_seq_id');
  const idxIns = cols.indexOf('pdbx_PDB_ins_code');
  const idxX = cols.indexOf('Cartn_x');
  const idxY = cols.indexOf('Cartn_y');
  const idxZ = cols.indexOf('Cartn_z');
  const idxModel = cols.indexOf('pdbx_PDB_model_num');

  const atoms = [];
  let firstModel = null;
  let seenKeys = new Set();

  for (; i < n; i++) {
    const raw = lines[i].trim();
    if (!raw || raw.startsWith('#') || raw === 'loop_' || raw.startsWith('_')) {
      if (atoms.length > 0 && (raw.startsWith('#') || raw === 'loop_' || raw.startsWith('_'))) break;
      continue;
    }
    const t = tokenizeCifLine(raw);
    if (t.length < cols.length) continue;

    if (idxModel >= 0) {
      const mnum = t[idxModel];
      if (firstModel === null) firstModel = mnum;
      else if (mnum !== firstModel) continue;
    }
    const elem = (idxElem >= 0 ? t[idxElem] : '').toUpperCase();
    if (elem === 'H' || elem === 'D' || elem === 'T') continue;

    const alt = idxAlt >= 0 ? t[idxAlt] : '.';
    if (alt !== '.' && alt !== '?' && alt !== '' && alt !== 'A') continue;

    const chain = (idxAuthAsym >= 0 && t[idxAuthAsym] !== '.' && t[idxAuthAsym] !== '?')
      ? t[idxAuthAsym] : (idxLabelAsym >= 0 ? t[idxLabelAsym] : 'A');
    const comp = ((idxAuthComp >= 0 && t[idxAuthComp] !== '.' && t[idxAuthComp] !== '?')
      ? t[idxAuthComp] : (idxLabelComp >= 0 ? t[idxLabelComp] : 'UNK')).toUpperCase();
    const seqStr = (idxAuthSeq >= 0 && t[idxAuthSeq] !== '.' && t[idxAuthSeq] !== '?')
      ? t[idxAuthSeq] : (idxLabelSeq >= 0 ? t[idxLabelSeq] : '1');
    const resi = parseInt(seqStr, 10) || 0;
    const ins = (idxIns >= 0 && t[idxIns] !== '.' && t[idxIns] !== '?') ? t[idxIns] : '';
    const atomName = (idxAuthAtom >= 0 && t[idxAuthAtom] !== '.' && t[idxAuthAtom] !== '?')
      ? t[idxAuthAtom] : (idxLabelAtom >= 0 ? t[idxLabelAtom] : elem);
    const het = idxGroup >= 0 ? (t[idxGroup] === 'HETATM') : !(comp in AA_ROLES);

    const dedupKey = `${chain}|${resi}|${ins}|${comp}|${atomName}`;
    if (seenKeys.has(dedupKey)) continue;
    seenKeys.add(dedupKey);

    atoms.push({
      het, elem, atom: atomName, resn: comp, chain, resi, ins,
      x: parseFloat(t[idxX]), y: parseFloat(t[idxY]), z: parseFloat(t[idxZ])
    });
  }
  return atoms;
}

// Parse _chem_comp_bond from RCSB CCD .cif for exact covalent bond orders on any crystal ligand!
function parseCcdBonds(ccdText) {
  if (!ccdText) return [];
  const lines = ccdText.split(/\r?\n/);
  let i = 0, n = lines.length;
  const cols = [];
  while (i < n) {
    if (lines[i].trim() === 'loop_') {
      let j = i + 1;
      const tmp = [];
      while (j < n && lines[j].trim().startsWith('_')) { tmp.push(lines[j].trim()); j++; }
      if (tmp.length > 0 && tmp[0].startsWith('_chem_comp_bond.')) {
        for (const c of tmp) cols.push(c.slice('_chem_comp_bond.'.length));
        i = j;
        break;
      }
    }
    i++;
  }
  if (!cols.length) return [];
  const i1 = cols.indexOf('atom_id_1');
  const i2 = cols.indexOf('atom_id_2');
  const io = cols.indexOf('value_order');
  const bonds = [];
  for (; i < n; i++) {
    const raw = lines[i].trim();
    if (!raw || raw.startsWith('#') || raw === 'loop_' || raw.startsWith('_')) {
      if (bonds.length > 0) break;
      continue;
    }
    const t = tokenizeCifLine(raw);
    if (t.length < cols.length) continue;
    const ordStr = (io >= 0 ? t[io] : 'SING').toUpperCase();
    const order = ordStr.startsWith('DOUB') ? 2 : (ordStr.startsWith('TRIP') ? 3 : 1);
    bonds.push([t[i1], t[i2], order]);
  }
  return bonds;
}

function atomsToPdbBlock(atoms) {
  const lines = [];
  let serial = 1;
  const chainMap = new Map();
  const alpha = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
  for (const a of atoms) {
    if (!chainMap.has(a.chain)) {
      const c1 = (a.chain && a.chain.length === 1 && /[A-Za-z0-9]/.test(a.chain))
        ? a.chain : alpha[chainMap.size % alpha.length];
      chainMap.set(a.chain, c1);
    }
    const ch1 = chainMap.get(a.chain);
    const rec = a.het ? 'HETATM' : 'ATOM  ';
    const ser = String(serial++).padStart(5, ' ');
    const an = a.atom.length >= 4 ? a.atom.slice(0, 4) : (' ' + a.atom).padEnd(4, ' ');
    const rn = (a.resn || 'LIG').slice(0, 3).padStart(3, ' ');
    const sq = String(Math.max(-999, Math.min(9999, a.resi))).padStart(4, ' ');
    const xs = a.x.toFixed(3).padStart(8, ' ');
    const ys = a.y.toFixed(3).padStart(8, ' ');
    const zs = a.z.toFixed(3).padStart(8, ' ');
    const el = (a.elem.length > 1 ? a.elem[0] + a.elem.slice(1).toLowerCase() : a.elem).padStart(2, ' ');
    lines.push(`${rec}${ser} ${an} ${rn} ${ch1}${sq}    ${xs}${ys}${zs}  1.00 20.00          ${el}`);
  }
  lines.push('END');
  return lines.join('\n');
}

function ligandToSdfBlock(ligAtoms, ccdBonds) {
  if (!ligAtoms.length || !ccdBonds.length) return null;
  const idxByName = new Map();
  ligAtoms.forEach((a, i) => idxByName.set(a.atom, i + 1));
  const validBonds = [];
  for (const [b1, b2, ord] of ccdBonds) {
    if (idxByName.has(b1) && idxByName.has(b2)) {
      validBonds.push([idxByName.get(b1), idxByName.get(b2), ord]);
    }
  }
  if (!validBonds.length) return null;
  const lines = ['Ligand', '  ResFragAtlas3D', '',
    String(ligAtoms.length).padStart(3, ' ') + String(validBonds.length).padStart(3, ' ') + '  0  0  0  0  0  0  0  0999 V2000'
  ];
  for (const a of ligAtoms) {
    const el = (a.elem.length > 1 ? a.elem[0] + a.elem.slice(1).toLowerCase() : a.elem).padEnd(3, ' ');
    lines.push(`${a.x.toFixed(4).padStart(10, ' ')}${a.y.toFixed(4).padStart(10, ' ')}${a.z.toFixed(4).padStart(10, ' ')} ${el} 0  0  0  0  0  0  0  0  0  0  0  0`);
  }
  for (const [u, v, ord] of validBonds) {
    lines.push(`${String(u).padStart(3, ' ')}${String(v).padStart(3, ' ')}${String(ord).padStart(3, ' ')}  0  0  0  0`);
  }
  lines.push('M  END');
  return lines.join('\n');
}

async function loadExemplarCif(idx) {
  document.querySelectorAll('.ex-pill').forEach((el, i) => el.classList.toggle('active', i === idx));
  const ex = currentExemplars[idx];
  currentCtx._activeEx = ex;
  const pdbU = ex.pdb_id.toUpperCase();
  const ccdU = (ex.ligand_ccd || '').toUpperCase();
  document.getElementById('rcsbLink').href = `https://www.rcsb.org/structure/${pdbU}`;
  document.getElementById('modalTitle').textContent = `Fetching ${pdbU}.cif directly from RCSB PDB...`;
  document.getElementById('modalSubtitle').textContent = `${currentCtx.residue} · ${currentCtx.itype}`;
  document.getElementById('viewer3d').innerHTML = '';

  try {
    const pCif = cifTextCache.has(pdbU)
      ? Promise.resolve(cifTextCache.get(pdbU))
      : fetch(`https://files.rcsb.org/download/${pdbU}.cif`).then(r => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.text();
        }).then(t => { cifTextCache.set(pdbU, t); return t; });

    const pCcd = (!ccdU) ? Promise.resolve('') : (
      ccdTextCache.has(ccdU)
        ? Promise.resolve(ccdTextCache.get(ccdU))
        : fetch(`https://files.rcsb.org/ligands/download/${ccdU}.cif`)
            .then(r => r.ok ? r.text() : '')
            .catch(() => '')
            .then(t => { ccdTextCache.set(ccdU, t); return t; })
    );

    const [cifTxt, ccdTxt] = await Promise.all([pCif, pCcd]);
    currentCifText = cifTxt;
    currentCcdText = ccdTxt;
    renderCurrent3D();
  } catch (err) {
    document.getElementById('modalTitle').textContent = `Could not fetch ${pdbU}.cif (${err.message})`;
  }
}

function findClosestResidueGroup(allAtoms, resType, refAtoms, excludeKey) {
  const groups = new Map();
  for (const a of allAtoms) {
    if (a.het || a.resn !== resType) continue;
    const k = `${a.chain}|${a.resi}|${a.ins}`;
    if (excludeKey && k === excludeKey) continue;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(a);
  }
  let bestGrp = [], bestD = 1e9;
  for (const grp of groups.values()) {
    for (const ra of grp) {
      for (const la of refAtoms) {
        const d = dist3(ra, la);
        if (d < bestD) { bestD = d; bestGrp = grp; }
      }
    }
  }
  return bestGrp;
}

function computeDashedContacts(resAtoms, resName, part, itype, ligAtoms) {
  const roles = AA_ROLES[resName] || {};
  let roleNames = [];
  if (part === 'backbone_N') roleNames = ['N'];
  else if (part === 'backbone_O') roleNames = ['O'];
  else if (itype === 'SaltBridge_Pos') roleNames = roles.neg || [];
  else if (itype === 'SaltBridge_Neg') roleNames = roles.pos || [];
  else if (itype === 'HBD' || itype === 'HalogenBond') roleNames = roles.hba || [];
  else if (itype === 'HBA') roleNames = roles.hbd || [];
  else if (itype === 'SulfurPi') roleNames = roles.sulfur || [];
  else if (itype.includes('Pi')) roleNames = roles.ring || roles.pos || [];
  else roleNames = roles.hyd || [];

  let rAnchors = resAtoms.filter(a => roleNames.includes(a.atom));
  if (!rAnchors.length) rAnchors = resAtoms;

  if (part === 'sidechain' && (itype.startsWith('PiStacking') || itype === 'CationPi_LigCation') && roles.ring) {
    const ringPts = resAtoms.filter(a => roles.ring.includes(a.atom));
    if (ringPts.length >= 5) {
      rAnchors = [{
        atom: 'Ring',
        x: ringPts.reduce((s,a)=>s+a.x,0)/ringPts.length,
        y: ringPts.reduce((s,a)=>s+a.y,0)/ringPts.length,
        z: ringPts.reduce((s,a)=>s+a.z,0)/ringPts.length
      }];
    }
  }

  let lAnchors = ligAtoms.filter(a => {
    if (itype === 'HalogenBond') return ['CL','BR','I'].includes(a.elem);
    if (itype.includes('SaltBridge') || itype === 'HBD' || itype === 'HBA' || itype === 'CationPi_LigCation') {
      return ['N','O','S','F','P'].includes(a.elem);
    }
    return true;
  });
  if (!lAnchors.length) lAnchors = ligAtoms;

  const pairs = [];
  const cutoff = itype.includes('Pi') ? 6.2 : (itype.includes('SaltBridge') ? 4.9 : 4.5);
  for (const ra of rAnchors) {
    for (const la of lAnchors) {
      pairs.push({ d: dist3(ra, la), ra, la });
    }
  }
  pairs.sort((a, b) => a.d - b.d);
  let inCut = pairs.filter(p => p.d <= cutoff);
  if (!inCut.length && pairs.length) inCut = [pairs[0]];

  const maxLines = (itype.includes('SaltBridge') || itype === 'HBD' || itype === 'HBA') ? 2 : 1;
  const chosen = [];
  const usedR = new Set();
  for (const p of inCut) {
    if (chosen.length >= maxLines) break;
    if (chosen.length > 0 && usedR.has(p.ra.atom) && p.d > inCut[0].d + 0.4) continue;
    usedR.add(p.ra.atom);
    chosen.push({ ...p, color: ITYPE_COLOR[itype] || '#facc15' });
  }
  return chosen;
}

function renderCurrent3D() {
  const vEl = document.getElementById('viewer3d');
  vEl.innerHTML = '';
  if (!currentCifText || !window.$3Dmol || !currentCtx || !currentCtx._activeEx) return;
  const ex = currentCtx._activeEx;
  const showPocket = document.getElementById('chkPocket').checked;
  const showLabels = document.getElementById('chkLabels').checked;

  const allAtoms = parseMmCifAtoms(currentCifText);
  if (!allAtoms.length) {
    document.getElementById('modalSubtitle').textContent = 'Could not parse mmCIF atoms.';
    return;
  }

  // Group all instances of ligand_ccd
  const ccdU = (ex.ligand_ccd || '').toUpperCase();
  const ligGroups = new Map();
  for (const a of allAtoms) {
    if (a.resn === ccdU) {
      const k = `${a.chain}|${a.resi}|${a.ins}`;
      if (!ligGroups.has(k)) ligGroups.set(k, []);
      ligGroups.get(k).push(a);
    }
  }

  // Locate target residue 1 (exact auth_asym_id + auth_seq_id, or closest in pair mode)
  let targetAtoms = [];
  let ligAtoms = [];
  const actualRes = (ex.residue && ex.residue !== 'BACKBONE') ? ex.residue : currentCtx.residue;
  if (ex.chain_id && ex.res_seq) {
    targetAtoms = allAtoms.filter(a => !a.het && a.chain === ex.chain_id && a.resi === Number(ex.res_seq) && (!actualRes || actualRes === 'BACKBONE' || a.resn === actualRes));
    if (!targetAtoms.length) {
      targetAtoms = allAtoms.filter(a => !a.het && a.resi === Number(ex.res_seq) && (!actualRes || actualRes === 'BACKBONE' || a.resn === actualRes));
    }
  }

  if (targetAtoms.length && ligGroups.size > 0) {
    let bestD = 1e9;
    for (const grp of ligGroups.values()) {
      for (const la of grp) {
        for (const ta of targetAtoms) {
          const d = dist3(la, ta);
          if (d < bestD) { bestD = d; ligAtoms = grp; }
        }
      }
    }
  } else if (ligGroups.size > 0) {
    // Pair mode or fallback: pick ligand copy that minimizes distance to res1 (+ res2)
    let bestScore = 1e9;
    for (const grp of ligGroups.values()) {
      const c1 = findClosestResidueGroup(allAtoms, currentCtx.residue, grp, null);
      if (!c1.length) continue;
      let sc = Math.min(...c1.flatMap(ra => grp.map(la => dist3(ra, la))));
      if (currentCtx.res2) {
        const k1 = `${c1[0].chain}|${c1[0].resi}|${c1[0].ins}`;
        const c2 = findClosestResidueGroup(allAtoms, currentCtx.res2, grp, k1);
        if (c2.length) sc += Math.min(...c2.flatMap(ra => grp.map(la => dist3(ra, la))));
      }
      if (sc < bestScore) { bestScore = sc; ligAtoms = grp; targetAtoms = c1; }
    }
  }

  let secondAtoms = [];
  if (currentCtx.res2 && ligAtoms.length) {
    const k1 = targetAtoms.length ? `${targetAtoms[0].chain}|${targetAtoms[0].resi}|${targetAtoms[0].ins}` : null;
    secondAtoms = findClosestResidueGroup(allAtoms, currentCtx.res2, ligAtoms, k1);
  }

  const viewer = $3Dmol.createViewer(vEl, { backgroundColor: '#0b1220' });
  const focusModels = [];

  const t1Key = targetAtoms.length ? `${targetAtoms[0].chain}|${targetAtoms[0].resi}|${targetAtoms[0].ins}` : '';
  const t2Key = secondAtoms.length ? `${secondAtoms[0].chain}|${secondAtoms[0].resi}|${secondAtoms[0].ins}` : '';
  const ligKey = ligAtoms.length ? `${ligAtoms[0].chain}|${ligAtoms[0].resi}|${ligAtoms[0].ins}` : '';

  // Pocket residues within 5.5 A
  const pocketResKeys = new Set();
  if (ligAtoms.length) {
    for (const a of allAtoms) {
      if (a.het) continue;
      const rk = `${a.chain}|${a.resi}|${a.ins}`;
      if (rk === t1Key || rk === t2Key || rk === ligKey) continue;
      for (const la of ligAtoms) {
        if (dist3(a, la) <= 5.5) { pocketResKeys.add(rk); break; }
      }
    }
  }
  if (showPocket && pocketResKeys.size > 0) {
    const pAtoms = allAtoms.filter(a => !a.het && pocketResKeys.has(`${a.chain}|${a.resi}|${a.ins}`));
    const mP = viewer.addModel(atomsToPdbBlock(pAtoms), 'pdb');
    mP.setStyle({}, { stick: { radius: 0.08, colorscheme: 'grayCarbon', opacity: 0.45 }, line: { color: '#475569', opacity: 0.5 } });
  }

  if (targetAtoms.length) {
    const mT1 = viewer.addModel(atomsToPdbBlock(targetAtoms), 'pdb');
    mT1.setStyle({}, { stick: { radius: 0.22, colorscheme: 'cyanCarbon' }, sphere: { scale: 0.22, colorscheme: 'cyanCarbon' } });
    focusModels.push(mT1);
    if (showLabels) {
      viewer.addLabel(`${targetAtoms[0].resn} ${targetAtoms[0].resi} (${targetAtoms[0].chain})`, {
        position: { x: targetAtoms[0].x, y: targetAtoms[0].y + 0.9, z: targetAtoms[0].z },
        fontSize: 12, fontColor: '#7dd3fc', backgroundColor: '#0f172a',
        backgroundOpacity: 0.78, borderColor: '#38bdf8', borderThickness: 1
      });
    }
  }

  if (secondAtoms.length) {
    const mT2 = viewer.addModel(atomsToPdbBlock(secondAtoms), 'pdb');
    mT2.setStyle({}, { stick: { radius: 0.22, colorscheme: 'magentaCarbon' }, sphere: { scale: 0.22, colorscheme: 'magentaCarbon' } });
    focusModels.push(mT2);
    if (showLabels) {
      viewer.addLabel(`${secondAtoms[0].resn} ${secondAtoms[0].resi} (${secondAtoms[0].chain})`, {
        position: { x: secondAtoms[0].x, y: secondAtoms[0].y + 0.9, z: secondAtoms[0].z },
        fontSize: 12, fontColor: '#f5d0fe', backgroundColor: '#0f172a',
        backgroundOpacity: 0.78, borderColor: '#e879f9', borderThickness: 1
      });
    }
  }

  if (ligAtoms.length) {
    const ccdBonds = parseCcdBonds(currentCcdText);
    const sdf = ligandToSdfBlock(ligAtoms, ccdBonds);
    const mL = sdf ? viewer.addModel(sdf, 'sdf') : viewer.addModel(atomsToPdbBlock(ligAtoms), 'pdb');
    mL.setStyle({}, { stick: { radius: 0.23, colorscheme: 'greenCarbon' }, sphere: { scale: 0.23, colorscheme: 'greenCarbon' } });
    focusModels.push(mL);
  }

  const chosen = [];
  if (targetAtoms.length && ligAtoms.length) {
    chosen.push(...computeDashedContacts(targetAtoms, currentCtx.residue, currentCtx.part, currentCtx.itype, ligAtoms));
  }
  if (secondAtoms.length && ligAtoms.length) {
    chosen.push(...computeDashedContacts(secondAtoms, currentCtx.res2, currentCtx.part2 || 'sidechain', currentCtx.itype2 || 'HBD', ligAtoms));
  }

  for (const c of chosen) {
    viewer.addCylinder({
      start: { x: c.ra.x, y: c.ra.y, z: c.ra.z },
      end: { x: c.la.x, y: c.la.y, z: c.la.z },
      radius: 0.06, fromCap: 1, toCap: 1,
      dashed: true, dashLength: 0.22, gapLength: 0.16, color: c.color
    });
    if (showLabels) {
      viewer.addLabel(`${c.ra.atom}···${c.la.atom} ${c.d.toFixed(2)} A`, {
        position: { x: (c.ra.x+c.la.x)/2, y: (c.ra.y+c.la.y)/2, z: (c.ra.z+c.la.z)/2 },
        fontSize: 11, fontColor: c.color, backgroundColor: '#0f172a', backgroundOpacity: 0.85
      });
    }
  }

  const t1Title = targetAtoms.length ? `${targetAtoms[0].resn} ${targetAtoms[0].resi} (${targetAtoms[0].chain})` : currentCtx.residue;
  const t2Title = secondAtoms.length ? ` + ${secondAtoms[0].resn} ${secondAtoms[0].resi} (${secondAtoms[0].chain})` : '';
  document.getElementById('modalTitle').textContent =
    `${ex.pdb_id} (${ex.resolution ? Number(ex.resolution).toFixed(2) : '?'} A) — ${t1Title}${t2Title} ↔ ${ccdU}`;
  document.getElementById('modalSubtitle').textContent = `${currentCtx.part} · ${currentCtx.itype}`;

  viewer.resize();
  if (focusModels.length) {
    try { viewer.zoomTo({ model: focusModels }); viewer.zoom(0.84); } catch (e) { viewer.zoomTo(); }
  } else {
    viewer.zoomTo();
  }
  viewer.render();

  const cSummary = chosen.map(c => `${c.ra.atom}···${c.la.atom} (${c.d.toFixed(2)} A)`).join(' | ');
  document.getElementById('modalMeta').textContent =
    `Pocket context: ${pocketResKeys.size} surrounding residues | Contacts: ${cSummary || 'N/A'} | Fragment: ${currentCtx.attachment_smiles}`;
}

function closeModal() { document.getElementById('modalBg').style.display = 'none'; }
init();
</script>
</body>
</html>
"""


def export_static_pages(
    db_path: str | Path,
    out_dir: str | Path = Path("docs"),
    top_per_bucket: int = 50,
    min_clusters_default: int = 2,
) -> dict[str, Any]:
    """Export SQLite database into a compact sharded static website in `out_dir`."""
    eng = ResFragQueryEngine(db_path)
    out = Path(out_dir)
    aa_dir = out / "data" / "aa"
    pair_dir = out / "data" / "pairs"
    aa_dir.mkdir(parents=True, exist_ok=True)
    pair_dir.mkdir(parents=True, exist_ok=True)

    # 1. Overview metadata
    overview = eng.get_overview()
    (out / "data" / "overview.json").write_text(
        json.dumps(overview, separators=(",", ":")), encoding="utf-8"
    )

    # 2. Per-amino-acid sharded JSONs (top_per_bucket per part x level x interaction_type!)
    parts = ("sidechain", "backbone_N", "backbone_O")
    levels = ("building_block", "motif", "ring_core")
    itypes = (
        "SaltBridge_Pos", "SaltBridge_Neg", "HBD", "HBA",
        "PiStacking_Parallel", "PiStacking_TShaped",
        "CationPi_LigCation", "CationPi_ResCation",
        "HalogenBond", "SulfurPi", "Hydrophobic",
    )
    total_aa_rows = 0

    for aa in STANDARD_20_AAS:
        aa_rows: list[dict[str, Any]] = []
        for part in parts:
            for level in levels:
                for itype in itypes:
                    rows = eng.lookup_residue_fragments(
                        residue=aa,
                        part=part,
                        interaction_types=[itype],
                        frag_level=level,
                        sort_by="balanced",
                        exclude_cofactors=True,
                        exclude_pains=True,
                        min_nr_clusters=min_clusters_default,
                        top_k=top_per_bucket,
                        include_exemplars=3,
                    )
                    for r in rows:
                        aa_rows.append({
                            "part": r["part"],
                            "interaction_type": r["interaction_type"],
                            "frag_level": r["frag_level"],
                            "frag_id": r["frag_id"],
                            "smiles": r["smiles"],
                            "attachment_smiles": r["attachment_smiles"],
                            "contact_atom_idxs": r["contact_atom_idxs"],
                            "nr_count": r["nr_count"],
                            "enrichment_ratio": round(float(r["enrichment_ratio"]), 2),
                            "pmi_score": round(float(r["pmi_score"]), 2),
                            "balanced_score": round(float(r["balanced_score"]), 3),
                            "mw": round(float(r["mw"]), 1),
                            "clogp": round(float(r["clogp"]), 2),
                            "tpsa": round(float(r["tpsa"]), 1),
                            "sa_score": round(float(r["sa_score"]), 2),
                            "exemplars": [
                                {
                                    "pdb_id": ex["pdb_id"],
                                    "chain_id": ex["chain_id"],
                                    "res_seq": ex["res_seq"],
                                    "ligand_ccd": ex["ligand_ccd"],
                                    "resolution": round(float(ex["resolution"]), 2) if ex.get("resolution") is not None else None,
                                    "distance": round(float(ex["distance"]), 2) if ex.get("distance") is not None else None,
                                }
                                for ex in r.get("exemplars", [])
                            ],
                        })
        total_aa_rows += len(aa_rows)
        (aa_dir / f"{aa}.json").write_text(
            json.dumps(aa_rows, separators=(",", ":")), encoding="utf-8"
        )

    # 2b. Export pooled BACKBONE.json (backbone_N + backbone_O across all 20 AAs)
    bb_rows: list[dict[str, Any]] = []
    for bb_part in ("backbone_N", "backbone_O"):
        for level in levels:
            for itype in ("HBA", "HBD", "HalogenBond"):
                rows = eng.lookup_backbone_fragments(
                    part=bb_part,
                    interaction_types=[itype],
                    frag_level=level,
                    sort_by="balanced",
                    exclude_cofactors=True,
                    exclude_pains=True,
                    min_nr_clusters=min_clusters_default,
                    top_k=max(top_per_bucket, 80),
                    include_exemplars=3,
                )
                for r in rows:
                    bb_rows.append({
                        "part": r["part"],
                        "interaction_type": r["interaction_type"],
                        "frag_level": r["frag_level"],
                        "frag_id": r["frag_id"],
                        "smiles": r["smiles"],
                        "attachment_smiles": r["attachment_smiles"],
                        "contact_atom_idxs": r["contact_atom_idxs"],
                        "nr_count": r["nr_count"],
                        "enrichment_ratio": round(float(r["enrichment_ratio"]), 2),
                        "pmi_score": round(float(r["pmi_score"]), 2),
                        "balanced_score": round(float(r["balanced_score"]), 3),
                        "mw": round(float(r["mw"]), 1),
                        "clogp": round(float(r["clogp"]), 2),
                        "tpsa": round(float(r["tpsa"]), 1),
                        "sa_score": round(float(r["sa_score"]), 2),
                        "exemplars": [
                            {
                                "pdb_id": ex["pdb_id"],
                                "chain_id": ex["chain_id"],
                                "res_seq": ex["res_seq"],
                                "residue": ex.get("residue", ""),
                                "ligand_ccd": ex["ligand_ccd"],
                                "resolution": round(float(ex["resolution"]), 2) if ex.get("resolution") is not None else None,
                                "distance": round(float(ex["distance"]), 2) if ex.get("distance") is not None else None,
                            }
                            for ex in r.get("exemplars", [])
                        ],
                    })
    total_aa_rows += len(bb_rows)
    (aa_dir / "BACKBONE.json").write_text(
        json.dumps(bb_rows, separators=(",", ":")), encoding="utf-8"
    )

    # 3. Sharded dual-residue bridging JSONs per first amino acid
    total_pair_rows = 0
    for r1 in STANDARD_20_AAS:
        p_rows: list[dict[str, Any]] = []
        for r2 in STANDARD_20_AAS:
            hits = eng.lookup_residue_pair_fragments(
                res1=r1,
                res2=r2,
                min_nr_clusters=min_clusters_default,
                top_k=25,
            )
            for h in hits:
                p_rows.append({
                    "res1": h["res1"],
                    "part1": h["part1"],
                    "itype1": h["itype1"],
                    "res2": h["res2"],
                    "part2": h["part2"],
                    "itype2": h["itype2"],
                    "frag_id": h["frag_id"],
                    "smiles": h["smiles"],
                    "attachment_smiles": h["attachment_smiles"],
                    "nr_count": h["nr_count"],
                    "median_resolution": round(float(h["median_resolution"]), 2) if h.get("median_resolution") is not None else None,
                    "exemplar_pdb": h["exemplar_pdb"],
                    "exemplar_ccd": h["exemplar_ccd"],
                    "mw": round(float(h["mw"]), 1),
                    "clogp": round(float(h["clogp"]), 2),
                    "tpsa": round(float(h["tpsa"]), 1),
                })
        # Deduplicate symmetric pairs inside r1 shard
        seen_keys: set[tuple] = set()
        dedup_p: list[dict[str, Any]] = []
        for item in sorted(p_rows, key=lambda x: x["nr_count"], reverse=True):
            k = (item["res1"], item["part1"], item["itype1"], item["res2"], item["part2"], item["itype2"], item["frag_id"])
            if k not in seen_keys:
                seen_keys.add(k)
                dedup_p.append(item)
        total_pair_rows += len(dedup_p)
        (pair_dir / f"{r1}.json").write_text(
            json.dumps(dedup_p, separators=(",", ":")), encoding="utf-8"
        )

    # 4. Write SPA index.html and .nojekyll
    (out / "index.html").write_text(_STATIC_INDEX_HTML, encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    logger.info(
        "Exported static GitHub Pages bundle to %s (%d AA rows, %d pair rows, %.2f MB total)",
        out, total_aa_rows, total_pair_rows, total_bytes / 1e6,
    )
    return {
        "out_dir": str(out),
        "aa_rows": total_aa_rows,
        "pair_rows": total_pair_rows,
        "total_mb": round(total_bytes / 1e6, 2),
    }
