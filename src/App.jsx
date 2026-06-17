import { useState, useEffect, useRef, useCallback } from "react";

// ─── CONSTANTS ───────────────────────────────────────────────────────────────
const CATEGORIES = [
  { id: "supervised",   label: "Supervised Learning",     emoji: "🎯" },
  { id: "unsupervised", label: "Unsupervised Learning",   emoji: "🔵" },
  { id: "neural",       label: "Neural Networks & DL",    emoji: "🧠" },
  { id: "evaluation",  label: "Model Evaluation",         emoji: "📊" },
];

const ALGOS = {
  supervised: [
    { id: "linreg",   label: "Linear Regression" },
    { id: "logreg",   label: "Logistic Regression" },
    { id: "knn",      label: "K-Nearest Neighbors" },
    { id: "svm",      label: "SVM" },
    { id: "dtree",    label: "Decision Tree" },
    { id: "rfforest", label: "Random Forest" },
    { id: "naive",    label: "Naive Bayes" },
  ],
  unsupervised: [
    { id: "kmeans",   label: "K-Means" },
    { id: "dbscan",   label: "DBSCAN" },
    { id: "pca",      label: "PCA" },
    { id: "hier",     label: "Hierarchical Clustering" },
  ],
  neural: [
    { id: "perceptron", label: "Perceptron" },
    { id: "activation", label: "Activation Functions" },
    { id: "backprop",   label: "Backpropagation" },
    { id: "cnn",        label: "CNN Architecture" },
  ],
  evaluation: [
    { id: "confmat",  label: "Confusion Matrix" },
    { id: "rocauc",   label: "ROC-AUC Curve" },
    { id: "biasvar",  label: "Bias vs Variance" },
    { id: "crossval", label: "Cross Validation" },
  ],
};

const ACCENT = "#818cf8";
const ACCENT2 = "#a78bfa";
const GREEN = "#34d399";
const RED = "#f87171";
const YELLOW = "#fbbf24";
const BLUE = "#60a5fa";
const PINK = "#f472b6";
const BG = "#0f172a";
const CARD = "#1e293b";
const BORDER = "#334155";
const TEXT = "#e2e8f0";
const MUTED = "#64748b";

// ─── HELPERS ─────────────────────────────────────────────────────────────────
const rnd = (min, max) => Math.random() * (max - min) + min;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const sigmoid = x => 1 / (1 + Math.exp(-x));
const relu = x => Math.max(0, x);
const tanh = x => Math.tanh(x);

function useCanvas(drawFn, deps = []) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = c.offsetWidth * window.devicePixelRatio;
    c.height = c.offsetHeight * window.devicePixelRatio;
    const ctx = c.getContext("2d");
    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    drawFn(ctx, c.offsetWidth, c.offsetHeight);
  }, deps);
  return ref;
}

// ─── VISUALIZATIONS ──────────────────────────────────────────────────────────

// 1. LINEAR REGRESSION
function LinearRegression() {
  const [noise, setNoise] = useState(30);
  const [nPts, setNPts] = useState(40);
  const [pts, setPts] = useState([]);
  const [stats, setStats] = useState({});

  const generate = useCallback(() => {
    const p = [];
    for (let i = 0; i < nPts; i++) {
      const x = i / nPts;
      const y = clamp(0.6 * x + 0.1 + (Math.random() - 0.5) * (noise / 180), 0, 1);
      p.push([x, y]);
    }
    const xs = p.map(q => q[0]), ys = p.map(q => q[1]);
    const mx = xs.reduce((a, b) => a + b) / nPts;
    const my = ys.reduce((a, b) => a + b) / nPts;
    let num = 0, den = 0;
    for (let i = 0; i < nPts; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
    const slope = den ? num / den : 0;
    const intercept = my - slope * mx;
    const pred = xs.map(x => slope * x + intercept);
    const ssTot = ys.reduce((a, y) => a + (y - my) ** 2, 0);
    const ssRes = ys.reduce((a, y, i) => a + (y - pred[i]) ** 2, 0);
    const r2 = ssTot ? Math.max(0, 1 - ssRes / ssTot) : 0;
    setPts(p); setStats({ slope: slope.toFixed(2), intercept: intercept.toFixed(2), r2: r2.toFixed(3), mse: (ssRes / nPts).toFixed(4) });
  }, [noise, nPts]);

  useEffect(() => { generate(); }, [generate]);

  const canvasRef = useCanvas((ctx, W, H) => {
    if (!pts.length) return;
    const pad = 40;
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const mx = xs.reduce((a,b)=>a+b)/pts.length, my = ys.reduce((a,b)=>a+b)/pts.length;
    let num=0,den=0;
    for(let i=0;i<pts.length;i++){num+=(xs[i]-mx)*(ys[i]-my);den+=(xs[i]-mx)**2;}
    const slope=den?num/den:0, intercept=my-slope*mx;
    const tx = v => pad + v * (W - pad * 2);
    const ty = v => H - pad - v * (H - pad * 2);
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER; ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){
      ctx.beginPath(); ctx.moveTo(pad,ty(i*0.25)); ctx.lineTo(W-pad,ty(i*0.25)); ctx.stroke();
      ctx.fillStyle=MUTED; ctx.font="10px sans-serif"; ctx.textAlign="right";
      ctx.fillText((i*0.25).toFixed(2),pad-4,ty(i*0.25)+3);
    }
    // residuals
    pts.forEach(([x,y]) => {
      const px=tx(x), py=ty(y), ry=ty(slope*x+intercept);
      ctx.beginPath(); ctx.moveTo(px,py); ctx.lineTo(px,ry);
      ctx.strokeStyle="#f8717140"; ctx.lineWidth=1; ctx.stroke();
    });
    pts.forEach(([x,y]) => {
      ctx.beginPath(); ctx.arc(tx(x),ty(y),4,0,Math.PI*2);
      ctx.fillStyle=ACCENT+"cc"; ctx.fill();
    });
    ctx.beginPath(); ctx.moveTo(tx(0),ty(intercept)); ctx.lineTo(tx(1),ty(slope+intercept));
    ctx.strokeStyle=GREEN; ctx.lineWidth=2.5; ctx.stroke();
  }, [pts]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Finds the best-fit line minimizing <b style={{color:TEXT}}>sum of squared residuals</b> (red lines). Adjust noise to see R² change.</p>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:16,marginBottom:16}}>
        <label style={{fontSize:12,color:MUTED}}>Noise: <b style={{color:TEXT}}>{noise}</b>
          <input type="range" min={0} max={100} value={noise} onChange={e=>setNoise(+e.target.value)} style={{width:"100%",marginTop:4}} />
        </label>
        <label style={{fontSize:12,color:MUTED}}>Points: <b style={{color:TEXT}}>{nPts}</b>
          <input type="range" min={10} max={100} value={nPts} onChange={e=>setNPts(+e.target.value)} style={{width:"100%",marginTop:4}} />
        </label>
      </div>
      <canvas ref={canvasRef} style={{width:"100%",height:220,borderRadius:8,background:"#0a1628"}} />
      <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8,marginTop:12}}>
        {[["R²",stats.r2],["MSE",stats.mse],["Slope",stats.slope],["Intercept",stats.intercept]].map(([l,v])=>(
          <div key={l} style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:"10px 12px",textAlign:"center"}}>
            <div style={{fontSize:16,fontWeight:700,color:ACCENT}}>{v}</div>
            <div style={{fontSize:10,color:MUTED,marginTop:2}}>{l}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// 2. LOGISTIC REGRESSION
function LogisticReg() {
  const [threshold, setThreshold] = useState(0.5);
  const canvasRef = useCanvas((ctx, W, H) => {
    const pad = 36;
    ctx.clearRect(0,0,W,H);
    const tx = v => pad + v*(W-pad*2);
    const ty = v => H-pad - v*(H-pad*2);
    ctx.strokeStyle=BORDER; ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){
      ctx.beginPath(); ctx.moveTo(pad,ty(i*0.25)); ctx.lineTo(W-pad,ty(i*0.25)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(tx(i*0.25),pad); ctx.lineTo(tx(i*0.25),H-pad); ctx.stroke();
      ctx.fillStyle=MUTED; ctx.font="10px sans-serif"; ctx.textAlign="right";
      ctx.fillText((i*0.25).toFixed(2),pad-4,ty(i*0.25)+3);
    }
    // sigmoid curve
    ctx.beginPath();
    for(let i=0;i<=200;i++){
      const x=i/200; const z=(x-0.5)*12; const y=sigmoid(z);
      i===0?ctx.moveTo(tx(x),ty(y)):ctx.lineTo(tx(x),ty(y));
    }
    ctx.strokeStyle=ACCENT; ctx.lineWidth=2.5; ctx.stroke();
    // threshold line
    const thr=threshold;
    ctx.beginPath(); ctx.moveTo(pad,ty(thr)); ctx.lineTo(W-pad,ty(thr));
    ctx.strokeStyle=YELLOW; ctx.lineWidth=1.5; ctx.setLineDash([6,3]); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle=YELLOW; ctx.font="11px sans-serif"; ctx.textAlign="left";
    ctx.fillText(`threshold = ${thr.toFixed(2)}`,pad+4,ty(thr)-6);
    // fill regions
    ctx.fillStyle=GREEN+"22";
    ctx.beginPath(); ctx.moveTo(pad,ty(thr));
    for(let i=0;i<=200;i++){const x=i/200;const z=(x-0.5)*12;const y=sigmoid(z);if(y>=thr)ctx.lineTo(tx(x),ty(y));}
    ctx.lineTo(W-pad,ty(thr)); ctx.closePath(); ctx.fill();
    ctx.fillStyle=RED+"22";
    ctx.beginPath(); ctx.moveTo(pad,ty(thr));
    for(let i=0;i<=200;i++){const x=i/200;const z=(x-0.5)*12;const y=sigmoid(z);if(y<thr)ctx.lineTo(tx(x),ty(y));}
    ctx.lineTo(W-pad,ty(0)); ctx.lineTo(pad,ty(0)); ctx.closePath(); ctx.fill();
    // labels
    ctx.fillStyle=GREEN; ctx.font="bold 11px sans-serif"; ctx.textAlign="center";
    ctx.fillText("Class 1 ✓",tx(0.8),ty(0.85));
    ctx.fillStyle=RED;
    ctx.fillText("Class 0 ✗",tx(0.2),ty(0.15));
    ctx.fillStyle=MUTED; ctx.font="10px sans-serif"; ctx.textAlign="center";
    ctx.fillText("σ(z) = 1/(1+e⁻ᶻ)",tx(0.5),H-8);
  }, [threshold]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Logistic regression applies a <b style={{color:TEXT}}>sigmoid function</b> to output probabilities (0–1). A threshold decides the class boundary.</p>
      <label style={{fontSize:12,color:MUTED}}>Decision threshold: <b style={{color:TEXT}}>{threshold.toFixed(2)}</b>
        <input type="range" min={0.1} max={0.9} step={0.01} value={threshold} onChange={e=>setThreshold(+e.target.value)} style={{width:"100%",marginTop:4,marginBottom:12}} />
      </label>
      <canvas ref={canvasRef} style={{width:"100%",height:220,borderRadius:8,background:"#0a1628"}} />
    </div>
  );
}

// 3. KNN
function KNN() {
  const [k, setK] = useState(3);
  const [testPt, setTestPt] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const data = useRef([]);
  const COLS = [GREEN, RED, BLUE];
  const CLABELS = ["Class A","Class B","Class C"];

  useEffect(() => {
    const d = [];
    [[0.22,0.65],[0.32,0.55],[0.18,0.50],[0.28,0.72],[0.25,0.58]].forEach(p=>d.push({x:p[0],y:p[1],c:0}));
    [[0.68,0.28],[0.75,0.38],[0.72,0.22],[0.62,0.32],[0.70,0.42]].forEach(p=>d.push({x:p[0],y:p[1],c:1}));
    [[0.52,0.78],[0.62,0.82],[0.55,0.68],[0.45,0.82],[0.58,0.72]].forEach(p=>d.push({x:p[0],y:p[1],c:2}));
    data.current = d;
  }, []);

  const classify = useCallback((x, y) => {
    const dists = data.current.map((p,i) => ({i, d: Math.hypot(p.x-x, p.y-y), c: p.c}));
    dists.sort((a,b)=>a.d-b.d);
    const neighbors = dists.slice(0,k);
    const votes = [0,0,0]; neighbors.forEach(n=>votes[n.c]++);
    const pred = votes.indexOf(Math.max(...votes));
    const conf = Math.round(votes[pred]/k*100);
    setTestPt({x,y}); setPrediction({cls:pred, conf, neighbors: neighbors.map(n=>n.i), radius: dists[k-1].d});
  }, [k]);

  const canvasRef = useRef(null);
  useEffect(() => {
    const c = canvasRef.current; if (!c) return;
    c.width = c.offsetWidth * window.devicePixelRatio;
    c.height = c.offsetHeight * window.devicePixelRatio;
    const ctx = c.getContext("2d");
    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    const W = c.offsetWidth, H = c.offsetHeight;
    const pad = 30;
    const tx = v => pad + v*(W-pad*2);
    const ty = v => H-pad - v*(H-pad*2);
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER; ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){
      ctx.beginPath(); ctx.moveTo(pad,ty(i*0.25)); ctx.lineTo(W-pad,ty(i*0.25)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(tx(i*0.25),pad); ctx.lineTo(tx(i*0.25),H-pad); ctx.stroke();
    }
    if(testPt && prediction) {
      ctx.beginPath(); ctx.arc(tx(testPt.x),ty(testPt.y),prediction.radius*(W-pad*2),0,Math.PI*2);
      ctx.strokeStyle=COLS[prediction.cls]+"66"; ctx.lineWidth=1.5; ctx.setLineDash([5,3]); ctx.stroke(); ctx.setLineDash([]);
      prediction.neighbors.forEach(i=>{
        const p=data.current[i];
        ctx.beginPath(); ctx.moveTo(tx(testPt.x),ty(testPt.y)); ctx.lineTo(tx(p.x),ty(p.y));
        ctx.strokeStyle=COLS[p.c]+"88"; ctx.lineWidth=1; ctx.stroke();
      });
    }
    data.current.forEach((p,i) => {
      const isNeighbor = prediction && prediction.neighbors.includes(i);
      ctx.beginPath(); ctx.arc(tx(p.x),ty(p.y),isNeighbor?7:5,0,Math.PI*2);
      ctx.fillStyle=COLS[p.c]+(isNeighbor?"ff":"aa"); ctx.fill();
      if(isNeighbor){ctx.strokeStyle="#fff";ctx.lineWidth=1.5;ctx.stroke();}
    });
    if(testPt && prediction) {
      ctx.beginPath(); ctx.arc(tx(testPt.x),ty(testPt.y),8,0,Math.PI*2);
      ctx.fillStyle=COLS[prediction.cls]; ctx.fill();
      ctx.strokeStyle="#fff"; ctx.lineWidth=2; ctx.stroke();
      ctx.fillStyle="#fff"; ctx.font="bold 10px sans-serif"; ctx.textAlign="center"; ctx.textBaseline="middle";
      ctx.fillText("?",tx(testPt.x),ty(testPt.y));
      ctx.textBaseline="alphabetic";
    }
    const lx=W-pad-90, ly=pad+12;
    CLABELS.forEach((l,i)=>{
      ctx.beginPath(); ctx.arc(lx,ly+i*18,4,0,Math.PI*2); ctx.fillStyle=COLS[i]; ctx.fill();
      ctx.fillStyle=MUTED; ctx.font="11px sans-serif"; ctx.textAlign="left"; ctx.fillText(l,lx+10,ly+i*18+4);
    });
    c._handler = (e) => {
      const r=c.getBoundingClientRect();
      const x=(e.clientX-r.left-pad)/(W-pad*2), y=1-(e.clientY-r.top-pad)/(H-pad*2);
      if(x>=0&&x<=1&&y>=0&&y<=1) classify(x,y);
    };
  }, [testPt, prediction, classify]);

  useEffect(() => {
    const c = canvasRef.current; if (!c) return;
    const handler = (e) => {
      const r=c.getBoundingClientRect();
      const W=c.offsetWidth, H=c.offsetHeight, pad=30;
      const x=(e.clientX-r.left-pad)/(W-pad*2), y=1-(e.clientY-r.top-pad)/(H-pad*2);
      if(x>=0&&x<=1&&y>=0&&y<=1) classify(x,y);
    };
    c.addEventListener("click",handler);
    return ()=>c.removeEventListener("click",handler);
  }, [classify]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>KNN classifies by <b style={{color:TEXT}}>majority vote of K nearest neighbors</b>. <b style={{color:YELLOW}}>Click the canvas</b> to classify a new point!</p>
      <label style={{fontSize:12,color:MUTED}}>K = <b style={{color:TEXT}}>{k}</b>
        <input type="range" min={1} max={9} step={2} value={k} onChange={e=>{setK(+e.target.value);setTestPt(null);setPrediction(null);}} style={{width:"100%",marginTop:4,marginBottom:12}} />
      </label>
      <canvas ref={canvasRef} style={{width:"100%",height:240,borderRadius:8,background:"#0a1628",cursor:"crosshair"}} />
      {prediction && <div style={{marginTop:10,padding:"10px 14px",background:"#0a1628",borderRadius:8,border:`1px solid ${COLS[prediction.cls]}44`,display:"flex",gap:16,alignItems:"center"}}>
        <span style={{fontSize:13,color:COLS[prediction.cls],fontWeight:600}}>{CLABELS[prediction.cls]}</span>
        <span style={{fontSize:12,color:MUTED}}>Confidence: <b style={{color:TEXT}}>{prediction.conf}%</b></span>
        <span style={{fontSize:12,color:MUTED}}>k={k} neighbors voted</span>
      </div>}
    </div>
  );
}

// 4. SVM
function SVM() {
  const [margin, setMargin] = useState(0.18);
  const canvasRef = useCanvas((ctx, W, H) => {
    const pad = 36;
    ctx.clearRect(0,0,W,H);
    const tx = v => pad + v*(W-pad*2);
    const ty = v => H-pad - v*(H-pad*2);
    ctx.strokeStyle=BORDER; ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){
      ctx.beginPath(); ctx.moveTo(pad,ty(i*0.25)); ctx.lineTo(W-pad,ty(i*0.25)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(tx(i*0.25),pad); ctx.lineTo(tx(i*0.25),H-pad); ctx.stroke();
    }
    const bluePoints=[[0.15,0.75],[0.22,0.62],[0.18,0.82],[0.10,0.68],[0.28,0.78],[0.20,0.55]];
    const redPoints=[[0.75,0.22],[0.82,0.35],[0.68,0.18],[0.78,0.42],[0.88,0.28],[0.70,0.32]];
    bluePoints.forEach(([x,y])=>{
      ctx.beginPath(); ctx.arc(tx(x),ty(y),5,0,Math.PI*2);
      ctx.fillStyle=BLUE+"cc"; ctx.fill();
    });
    redPoints.forEach(([x,y])=>{
      ctx.beginPath(); ctx.arc(tx(x),ty(y),5,0,Math.PI*2);
      ctx.fillStyle=RED+"cc"; ctx.fill();
    });
    // decision boundary
    ctx.beginPath(); ctx.moveTo(tx(0.1),ty(0.9)); ctx.lineTo(tx(0.9),ty(0.1));
    ctx.strokeStyle="#fff"; ctx.lineWidth=2; ctx.stroke();
    // margins
    const m=margin;
    ctx.beginPath(); ctx.moveTo(tx(0.1+m),ty(0.9)); ctx.lineTo(tx(0.9),ty(0.1-m));
    ctx.strokeStyle=BLUE+"88"; ctx.lineWidth=1.5; ctx.setLineDash([6,3]); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(tx(0.1),ty(0.9-m)); ctx.lineTo(tx(0.9-m),ty(0.1));
    ctx.strokeStyle=RED+"88"; ctx.lineWidth=1.5; ctx.stroke(); ctx.setLineDash([]);
    // margin shading
    ctx.fillStyle=ACCENT+"15";
    ctx.beginPath();
    ctx.moveTo(tx(0.1+m),ty(0.9)); ctx.lineTo(tx(0.9),ty(0.1-m));
    ctx.lineTo(tx(0.9-m),ty(0.1)); ctx.lineTo(tx(0.1),ty(0.9-m)); ctx.closePath(); ctx.fill();
    // support vectors
    [[0.22,0.62],[0.28,0.78]].forEach(([x,y])=>{
      ctx.beginPath(); ctx.arc(tx(x),ty(y),9,0,Math.PI*2);
      ctx.strokeStyle=BLUE; ctx.lineWidth=2; ctx.stroke();
    });
    [[0.75,0.22],[0.70,0.32]].forEach(([x,y])=>{
      ctx.beginPath(); ctx.arc(tx(x),ty(y),9,0,Math.PI*2);
      ctx.strokeStyle=RED; ctx.lineWidth=2; ctx.stroke();
    });
    ctx.fillStyle=TEXT; ctx.font="11px sans-serif"; ctx.textAlign="center";
    ctx.fillText("Decision Boundary",tx(0.5),ty(0.5)+20);
    ctx.fillStyle=MUTED; ctx.font="10px sans-serif";
    ctx.fillText(`Margin width = ${(margin*2).toFixed(2)}`,tx(0.5),H-8);
    ctx.fillStyle=ACCENT; ctx.font="bold 10px sans-serif";
    ctx.fillText("◯ = Support Vectors",tx(0.5),pad+14);
  }, [margin]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>SVM finds the <b style={{color:TEXT}}>hyperplane that maximizes the margin</b> between classes. Points on the margin boundary are <b style={{color:ACCENT}}>support vectors</b>.</p>
      <label style={{fontSize:12,color:MUTED}}>Margin width: <b style={{color:TEXT}}>{(margin*2).toFixed(2)}</b>
        <input type="range" min={0.05} max={0.35} step={0.01} value={margin} onChange={e=>setMargin(+e.target.value)} style={{width:"100%",marginTop:4,marginBottom:12}} />
      </label>
      <canvas ref={canvasRef} style={{width:"100%",height:240,borderRadius:8,background:"#0a1628"}} />
    </div>
  );
}

// 5. DECISION TREE
function DecisionTree() {
  const [depth, setDepth] = useState(3);
  const nodes = [
    {id:0,x:290,y:35,label:"Age > 30?",gini:"0.48",depth:0},
    {id:1,x:145,y:110,label:"Income > 50k?",gini:"0.42",depth:1},
    {id:2,x:435,y:110,label:"Credit > 700?",gini:"0.38",depth:1},
    {id:3,x:75,y:190,label:"✅ Approve",leaf:true,cls:"yes",gini:"0.12",depth:2},
    {id:4,x:215,y:190,label:"❌ Reject",leaf:true,cls:"no",gini:"0.18",depth:2},
    {id:5,x:360,y:190,label:"✅ Approve",leaf:true,cls:"yes",gini:"0.10",depth:2},
    {id:6,x:510,y:190,label:"❌ Reject",leaf:true,cls:"no",gini:"0.22",depth:2},
  ];
  const edges=[[0,1,"Yes"],[0,2,"No"],[1,3,"Yes"],[1,4,"No"],[2,5,"Yes"],[2,6,"No"]];
  const vis = nodes.filter(n => n.depth < depth);
  const visIds = new Set(vis.map(n=>n.id));
  const visEdges = depth>1 ? edges.filter(([f,t])=>visIds.has(f)&&visIds.has(t)) : [];

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Decision trees split data using <b style={{color:TEXT}}>feature thresholds</b> to maximize information gain. Each leaf gives a final prediction. Adjust depth to see tree grow!</p>
      <label style={{fontSize:12,color:MUTED}}>Tree depth: <b style={{color:TEXT}}>{depth}</b>
        <input type="range" min={1} max={3} step={1} value={depth} onChange={e=>setDepth(+e.target.value)} style={{width:"100%",marginTop:4,marginBottom:12}} />
      </label>
      <div style={{overflowX:"auto",background:"#0a1628",borderRadius:8,padding:"16px 8px"}}>
        <svg viewBox="0 0 580 260" width="100%" style={{minWidth:340}}>
          {visEdges.map(([f,t,lbl])=>{
            const fn=nodes[f],tn=nodes[t];
            return (<g key={`${f}-${t}`}>
              <line x1={fn.x} y1={fn.y+18} x2={tn.x} y2={tn.y-18} stroke={BORDER} strokeWidth="1.5"/>
              <text x={(fn.x+tn.x)/2} y={(fn.y+tn.y)/2} textAnchor="middle" fontSize="11" fill={MUTED}>{lbl}</text>
            </g>);
          })}
          {vis.map(n=>{
            const fill=n.leaf?(n.cls==="yes"?"#14532d":"#450a0a"):CARD;
            const stroke=n.leaf?(n.cls==="yes"?GREEN:RED):BORDER;
            const w=n.leaf?80:120,h=n.leaf?34:40;
            return (<g key={n.id}>
              <rect x={n.x-w/2} y={n.y-h/2} width={w} height={h} rx="7" fill={fill} stroke={stroke} strokeWidth="1.2"/>
              <text x={n.x} y={n.y+(n.leaf?4:-4)} textAnchor="middle" fontSize={n.leaf?11:10} fontWeight="600" fill={TEXT}>{n.label}</text>
              {!n.leaf&&<text x={n.x} y={n.y+12} textAnchor="middle" fontSize="9" fill={MUTED}>gini={n.gini}</text>}
            </g>);
          })}
        </svg>
      </div>
    </div>
  );
}

// 6. RANDOM FOREST
function RandomForest() {
  const [nTrees, setNTrees] = useState(5);
  const [votes, setVotes] = useState([]);
  useEffect(() => {
    const v = Array.from({length:nTrees},()=>Math.random()>0.38?"Yes":"No");
    setVotes(v);
  }, [nTrees]);
  const yesCount = votes.filter(v=>v==="Yes").length;
  const final = yesCount > nTrees/2 ? "✅ Approve" : "❌ Reject";

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Random Forest trains <b style={{color:TEXT}}>many decision trees on random subsets</b> and takes a majority vote. More trees = more stable predictions.</p>
      <label style={{fontSize:12,color:MUTED}}>Number of trees: <b style={{color:TEXT}}>{nTrees}</b>
        <input type="range" min={1} max={11} step={2} value={nTrees} onChange={e=>setNTrees(+e.target.value)} style={{width:"100%",marginTop:4,marginBottom:16}} />
      </label>
      <div style={{display:"flex",gap:8,flexWrap:"wrap",marginBottom:16,justifyContent:"center"}}>
        {votes.map((v,i)=>(
          <div key={i} style={{background:"#0a1628",border:`1px solid ${v==="Yes"?GREEN:RED}44`,borderRadius:8,padding:"10px 14px",textAlign:"center",minWidth:60}}>
            <div style={{fontSize:18,marginBottom:4}}>🌳</div>
            <div style={{fontSize:11,fontWeight:600,color:v==="Yes"?GREEN:RED}}>T{i+1}: {v}</div>
          </div>
        ))}
      </div>
      <div style={{background:"#0a1628",border:`2px solid ${yesCount>nTrees/2?GREEN:RED}`,borderRadius:10,padding:"14px 20px",textAlign:"center"}}>
        <div style={{fontSize:12,color:MUTED,marginBottom:4}}>Majority Vote ({yesCount}/{nTrees} say Yes)</div>
        <div style={{fontSize:20,fontWeight:700,color:yesCount>nTrees/2?GREEN:RED}}>{final}</div>
      </div>
      <button onClick={()=>setVotes(Array.from({length:nTrees},()=>Math.random()>0.38?"Yes":"No"))}
        style={{marginTop:12,padding:"8px 18px",background:CARD,border:`1px solid ${BORDER}`,borderRadius:6,color:TEXT,fontSize:12,cursor:"pointer",width:"100%"}}>
        🔄 Re-run Forest
      </button>
    </div>
  );
}

// 7. NAIVE BAYES
function NaiveBayes() {
  const [word, setWord] = useState("free");
  const words = {
    "free":   {spam:0.85,ham:0.15},
    "win":    {spam:0.80,ham:0.20},
    "money":  {spam:0.75,ham:0.25},
    "hello":  {spam:0.10,ham:0.90},
    "meeting":{spam:0.05,ham:0.95},
    "invoice":{spam:0.30,ham:0.70},
    "urgent": {spam:0.70,ham:0.30},
    "project":{spam:0.08,ham:0.92},
  };
  const data = words[word] || {spam:0.5,ham:0.5};

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Naive Bayes uses <b style={{color:TEXT}}>Bayes' theorem</b> with feature independence assumption: P(Spam|word) ∝ P(word|Spam) × P(Spam).</p>
      <div style={{display:"flex",gap:8,flexWrap:"wrap",marginBottom:16}}>
        {Object.keys(words).map(w=>(
          <button key={w} onClick={()=>setWord(w)}
            style={{padding:"5px 12px",borderRadius:999,border:`1px solid ${w===word?ACCENT:BORDER}`,background:w===word?ACCENT+"22":"transparent",color:w===word?ACCENT:MUTED,fontSize:12,cursor:"pointer"}}>
            "{w}"
          </button>
        ))}
      </div>
      <div style={{background:"#0a1628",borderRadius:8,padding:16,marginBottom:12}}>
        <div style={{fontSize:13,color:MUTED,marginBottom:12}}>P(class | word = "<b style={{color:TEXT}}>{word}</b>")</div>
        {[["🚫 Spam","spam",RED],[" ✅ Ham","ham",GREEN]].map(([label,key,col])=>(
          <div key={key} style={{marginBottom:10}}>
            <div style={{display:"flex",justifyContent:"space-between",marginBottom:4}}>
              <span style={{fontSize:13,color:col}}>{label}</span>
              <span style={{fontSize:13,fontWeight:700,color:col}}>{(data[key]*100).toFixed(0)}%</span>
            </div>
            <div style={{height:8,background:BORDER,borderRadius:99,overflow:"hidden"}}>
              <div style={{height:"100%",width:`${data[key]*100}%`,background:col,borderRadius:99,transition:"width 0.4s"}} />
            </div>
          </div>
        ))}
      </div>
      <div style={{fontSize:12,color:MUTED,background:"#0a1628",borderRadius:8,padding:12}}>
        <div style={{fontFamily:"monospace",color:ACCENT}}>P(Spam|"{word}") = P("{word}"|Spam) × P(Spam)</div>
        <div style={{fontFamily:"monospace",color:MUTED,marginTop:4}}>                P("{word}")</div>
      </div>
    </div>
  );
}

// 8. K-MEANS
function KMeans() {
  const COLS = [GREEN, RED, BLUE, YELLOW, PINK];
  const [k, setK] = useState(3);
  const [iter, setIter] = useState(0);
  const [pts, setPts] = useState([]);
  const [centroids, setCentroids] = useState([]);
  const [assign, setAssign] = useState([]);

  const init = useCallback((kv) => {
    const p = [];
    const centers = [[0.25,0.35],[0.65,0.70],[0.70,0.25],[0.30,0.75],[0.50,0.50]].slice(0,kv);
    centers.forEach(([cx,cy]) => {
      for(let i=0;i<16;i++) p.push([clamp(cx+rnd(-0.12,0.12),0.05,0.95), clamp(cy+rnd(-0.12,0.12),0.05,0.95)]);
    });
    const c = Array.from({length:kv},()=>[rnd(0.15,0.85),rnd(0.15,0.85)]);
    setPts(p); setCentroids(c); setAssign(p.map(()=>0)); setIter(0);
  }, []);

  useEffect(()=>init(k),[k,init]);

  const step = useCallback(() => {
    const a = pts.map(p => {
      let best=0, bestD=Infinity;
      centroids.forEach((c,i)=>{const d=Math.hypot(p[0]-c[0],p[1]-c[1]);if(d<bestD){bestD=d;best=i;}});
      return best;
    });
    const nc = centroids.map((_,i)=>{
      const members = pts.filter((_,j)=>a[j]===i);
      if(!members.length) return centroids[i];
      return [members.reduce((s,p)=>s+p[0],0)/members.length, members.reduce((s,p)=>s+p[1],0)/members.length];
    });
    setAssign(a); setCentroids(nc); setIter(v=>v+1);
  }, [pts, centroids]);

  const canvasRef = useRef(null);
  useEffect(()=>{
    const c=canvasRef.current; if(!c) return;
    c.width=c.offsetWidth*window.devicePixelRatio; c.height=c.offsetHeight*window.devicePixelRatio;
    const ctx=c.getContext("2d"); ctx.scale(window.devicePixelRatio,window.devicePixelRatio);
    const W=c.offsetWidth,H=c.offsetHeight,pad=30;
    const tx=v=>pad+v*(W-pad*2), ty=v=>H-pad-v*(H-pad*2);
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER; ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){ctx.beginPath();ctx.moveTo(pad,ty(i*0.25));ctx.lineTo(W-pad,ty(i*0.25));ctx.stroke();}
    pts.forEach((p,i)=>{
      ctx.beginPath(); ctx.arc(tx(p[0]),ty(p[1]),4,0,Math.PI*2);
      ctx.fillStyle=COLS[assign[i]||0]+"99"; ctx.fill();
    });
    centroids.forEach((c2,i)=>{
      const x=tx(c2[0]),y=ty(c2[1]);
      ctx.beginPath(); ctx.moveTo(x,y-10); ctx.lineTo(x+10,y+6); ctx.lineTo(x-10,y+6); ctx.closePath();
      ctx.fillStyle=COLS[i]; ctx.fill(); ctx.strokeStyle="#fff"; ctx.lineWidth=1.5; ctx.stroke();
    });
  }, [pts, centroids, assign]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>K-Means assigns points to nearest centroid (▲), then moves centroids to cluster means. Repeat until convergence.</p>
      <div style={{display:"flex",gap:12,flexWrap:"wrap",marginBottom:12}}>
        <label style={{fontSize:12,color:MUTED,flex:1}}>K clusters: <b style={{color:TEXT}}>{k}</b>
          <input type="range" min={2} max={5} value={k} onChange={e=>setK(+e.target.value)} style={{width:"100%",marginTop:4}} />
        </label>
      </div>
      <canvas ref={canvasRef} style={{width:"100%",height:220,borderRadius:8,background:"#0a1628",marginBottom:10}} />
      <div style={{display:"flex",gap:8,flexWrap:"wrap"}}>
        <button onClick={step} style={{flex:1,padding:"8px 0",background:CARD,border:`1px solid ${BORDER}`,borderRadius:6,color:TEXT,fontSize:12,cursor:"pointer"}}>Step → (iter {iter})</button>
        <button onClick={()=>{let i=0;const t=setInterval(()=>{step();if(++i>15)clearInterval(t);},180);}} style={{flex:1,padding:"8px 0",background:CARD,border:`1px solid ${BORDER}`,borderRadius:6,color:TEXT,fontSize:12,cursor:"pointer"}}>▶ Run to convergence</button>
        <button onClick={()=>init(k)} style={{flex:1,padding:"8px 0",background:CARD,border:`1px solid ${BORDER}`,borderRadius:6,color:TEXT,fontSize:12,cursor:"pointer"}}>↺ Reset</button>
      </div>
    </div>
  );
}

// 9. DBSCAN
function DBSCAN() {
  const [eps, setEps] = useState(0.12);
  const [minPts, setMinPts] = useState(3);
  const ptsRef = useRef([]);
  const [result, setResult] = useState([]);
  const COLS = [GREEN, BLUE, YELLOW, PINK, ACCENT];

  useEffect(()=>{
    const p=[];
    [[0.25,0.30],[0.65,0.65],[0.50,0.80]].forEach(([cx,cy])=>{
      for(let i=0;i<14;i++) p.push([clamp(cx+rnd(-0.08,0.08),0.05,0.95),clamp(cy+rnd(-0.08,0.08),0.05,0.95)]);
    });
    for(let i=0;i<6;i++) p.push([rnd(0.05,0.95),rnd(0.05,0.95)]);
    ptsRef.current=p;
  },[]);

  useEffect(()=>{
    const p=ptsRef.current;
    const neighbors=p.map((pt,i)=>p.reduce((a,p2,j)=>{if(i!==j&&Math.hypot(pt[0]-p2[0],pt[1]-p2[1])<=eps)a.push(j);return a;},[]) );
    const labels=p.map(()=>-1);
    let cluster=0;
    const visited=new Set();
    const queue=[];
    p.forEach((_,i)=>{
      if(visited.has(i))return;
      visited.add(i);
      if(neighbors[i].length<minPts){labels[i]=-1;return;}
      labels[i]=cluster;
      queue.push(...neighbors[i].filter(j=>!visited.has(j)));
      while(queue.length){
        const j=queue.shift();
        if(visited.has(j))continue;
        visited.add(j);
        labels[j]=cluster;
        if(neighbors[j].length>=minPts) queue.push(...neighbors[j].filter(x=>!visited.has(x)));
      }
      cluster++;
    });
    setResult(labels);
  },[eps,minPts]);

  const noise=result.filter(l=>l===-1).length;
  const nClusters=result.length?Math.max(...result)+1:0;

  const canvasRef = useCanvas((ctx,W,H)=>{
    const p=ptsRef.current; if(!p.length)return;
    const pad=30;
    const tx=v=>pad+v*(W-pad*2),ty=v=>H-pad-v*(H-pad*2);
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER;ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){ctx.beginPath();ctx.moveTo(pad,ty(i*0.25));ctx.lineTo(W-pad,ty(i*0.25));ctx.stroke();}
    p.forEach((pt,i)=>{
      const l=result[i]??-1;
      ctx.beginPath();ctx.arc(tx(pt[0]),ty(pt[1]),l===-1?3:5,0,Math.PI*2);
      ctx.fillStyle=l===-1?"#ffffff44":COLS[l%COLS.length]+"cc";ctx.fill();
      if(l===-1){ctx.strokeStyle="#ffffff44";ctx.lineWidth=1;ctx.stroke();}
    });
  },[result]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>DBSCAN groups densely connected points without needing to specify K. Points with fewer than minPts neighbors within ε are marked as <b style={{color:TEXT}}>noise</b>.</p>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:12,marginBottom:12}}>
        <label style={{fontSize:12,color:MUTED}}>ε (epsilon): <b style={{color:TEXT}}>{eps.toFixed(2)}</b>
          <input type="range" min={0.05} max={0.30} step={0.01} value={eps} onChange={e=>setEps(+e.target.value)} style={{width:"100%",marginTop:4}} />
        </label>
        <label style={{fontSize:12,color:MUTED}}>minPts: <b style={{color:TEXT}}>{minPts}</b>
          <input type="range" min={2} max={6} value={minPts} onChange={e=>setMinPts(+e.target.value)} style={{width:"100%",marginTop:4}} />
        </label>
      </div>
      <canvas ref={canvasRef} style={{width:"100%",height:220,borderRadius:8,background:"#0a1628",marginBottom:10}} />
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:8}}>
        <div style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:"10px",textAlign:"center"}}>
          <div style={{fontSize:20,fontWeight:700,color:ACCENT}}>{nClusters}</div>
          <div style={{fontSize:10,color:MUTED}}>Clusters found</div>
        </div>
        <div style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:"10px",textAlign:"center"}}>
          <div style={{fontSize:20,fontWeight:700,color:MUTED}}>{noise}</div>
          <div style={{fontSize:10,color:MUTED}}>Noise points</div>
        </div>
      </div>
    </div>
  );
}

// 10. PCA
function PCA() {
  const canvasRef = useCanvas((ctx,W,H)=>{
    const pad=40;
    ctx.clearRect(0,0,W,H);
    const cx=W/2, cy=H/2;
    ctx.strokeStyle=BORDER;ctx.lineWidth=0.5;
    ctx.beginPath();ctx.moveTo(pad,cy);ctx.lineTo(W-pad,cy);ctx.stroke();
    ctx.beginPath();ctx.moveTo(cx,pad);ctx.lineTo(cx,H-pad);ctx.stroke();
    const pts=[];
    for(let i=0;i<60;i++){
      const t=rnd(-1.5,1.5);
      pts.push([t*0.7+rnd(-0.15,0.15)*0.3, t*0.5+rnd(-0.15,0.15)*0.3]);
    }
    const tx=v=>cx+v*(W-pad*2)*0.42, ty=v=>cy-v*(H-pad*2)*0.42;
    pts.forEach(([x,y])=>{
      ctx.beginPath();ctx.arc(tx(x),ty(y),3.5,0,Math.PI*2);
      ctx.fillStyle=BLUE+"bb";ctx.fill();
    });
    // PC1 arrow
    ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(cx+120,cy-86);
    ctx.strokeStyle=GREEN;ctx.lineWidth=2.5;ctx.stroke();
    ctx.fillStyle=GREEN;ctx.font="bold 11px sans-serif";ctx.textAlign="left";
    ctx.fillText("PC1 (max variance)",cx+124,cy-82);
    // PC2 arrow
    ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(cx+60,cy+84);
    ctx.strokeStyle=YELLOW;ctx.lineWidth=2.5;ctx.stroke();
    ctx.fillStyle=YELLOW;ctx.font="bold 11px sans-serif";
    ctx.fillText("PC2 (orthogonal)",cx+64,cy+90);
    // projections
    pts.slice(0,15).forEach(([x,y])=>{
      const dot=x*0.82+y*0.57;
      const px2=dot*0.82, py2=dot*0.57;
      ctx.beginPath();ctx.moveTo(tx(x),ty(y));ctx.lineTo(tx(px2),ty(py2));
      ctx.strokeStyle=GREEN+"44";ctx.lineWidth=0.8;ctx.stroke();
    });
    ctx.fillStyle=MUTED;ctx.font="10px sans-serif";ctx.textAlign="center";
    ctx.fillText("PCA projects data onto directions of maximum variance",W/2,H-10);
  },[]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>PCA finds <b style={{color:TEXT}}>principal components</b> — orthogonal directions of maximum variance. Projecting onto PC1 reduces dimensions while preserving the most information.</p>
      <canvas ref={canvasRef} style={{width:"100%",height:240,borderRadius:8,background:"#0a1628"}} />
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:8,marginTop:12}}>
        {[["PC1","~72%","variance explained"],["PC2","~18%","variance explained"],["Remaining","~10%","discarded"]].map(([l,n,s])=>(
          <div key={l} style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:"10px",textAlign:"center"}}>
            <div style={{fontSize:14,fontWeight:700,color:l==="PC1"?GREEN:l==="PC2"?YELLOW:MUTED}}>{n}</div>
            <div style={{fontSize:10,color:MUTED,marginTop:2}}>{l}: {s}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// 11. HIERARCHICAL CLUSTERING
function Hierarchical() {
  const pts=[[0.2,0.8],[0.25,0.7],[0.3,0.75],[0.7,0.2],[0.75,0.3],[0.8,0.25],[0.5,0.5],[0.45,0.55]];
  const COLS2=[GREEN,RED,BLUE,YELLOW];
  const [level,setLevel]=useState(2);
  const clusters=[
    [[0],[1],[2],[3],[4],[5],[6],[7]],
    [[0,1],[2],[3,4],[5],[6,7]],
    [[0,1,2],[3,4,5],[6,7]],
    [[0,1,2,3,4,5,6,7]],
  ];
  const cur=clusters[Math.min(level-1,3)];

  const canvasRef=useCanvas((ctx,W,H)=>{
    const pad=30;
    const tx=v=>pad+v*(W-pad*2),ty=v=>H-pad-v*(H-pad*2);
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER;ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){ctx.beginPath();ctx.moveTo(pad,ty(i*0.25));ctx.lineTo(W-pad,ty(i*0.25));ctx.stroke();}
    cur.forEach((cluster,ci)=>{
      const col=COLS2[ci%COLS2.length];
      cluster.forEach(i=>{
        ctx.beginPath();ctx.arc(tx(pts[i][0]),ty(pts[i][1]),6,0,Math.PI*2);
        ctx.fillStyle=col+"cc";ctx.fill();
      });
      if(cluster.length>1){
        const mx=cluster.reduce((s,i)=>s+pts[i][0],0)/cluster.length;
        const my=cluster.reduce((s,i)=>s+pts[i][1],0)/cluster.length;
        const r=cluster.reduce((s,i)=>Math.max(s,Math.hypot(pts[i][0]-mx,pts[i][1]-my)),0)*1.3;
        ctx.beginPath();ctx.arc(tx(mx),ty(my),r*(W-pad*2),0,Math.PI*2);
        ctx.strokeStyle=col+"55";ctx.lineWidth=1.5;ctx.setLineDash([4,3]);ctx.stroke();ctx.setLineDash([]);
      }
    });
  },[level]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Hierarchical clustering builds a <b style={{color:TEXT}}>dendrogram</b> by merging closest clusters step by step. No need to specify K in advance.</p>
      <label style={{fontSize:12,color:MUTED}}>Merge level: <b style={{color:TEXT}}>{level}</b>
        <input type="range" min={1} max={4} value={level} onChange={e=>setLevel(+e.target.value)} style={{width:"100%",marginTop:4,marginBottom:12}} />
      </label>
      <canvas ref={canvasRef} style={{width:"100%",height:220,borderRadius:8,background:"#0a1628"}} />
      <div style={{textAlign:"center",marginTop:8,fontSize:12,color:MUTED}}>
        {cur.length} cluster{cur.length!==1?"s":""} at level {level} → merging nearest by Euclidean distance
      </div>
    </div>
  );
}

// 12. PERCEPTRON
function Perceptron() {
  const [w1,setW1]=useState(0.5);
  const [w2,setW2]=useState(0.5);
  const [bias,setBias]=useState(-0.3);
  const pts=[[0,0,0],[0,1,1],[1,0,1],[1,1,1]]; // OR gate
  const predict=(x1,x2)=>(w1*x1+w2*x2+bias)>0?1:0;
  const preds=pts.map(([x1,x2])=>predict(x1,x2));
  const correct=pts.filter(([x1,x2,y])=>predict(x1,x2)===y).length;

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>A perceptron fires if <b style={{color:TEXT}}>w₁x₁ + w₂x₂ + bias {">"} 0</b>. It's the building block of all neural networks. Try to classify OR gate below!</p>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:12,marginBottom:16}}>
        {[["w₁",w1,setW1],["w₂",w2,setW2],["bias",bias,setBias]].map(([l,v,s])=>(
          <label key={l} style={{fontSize:12,color:MUTED}}>{l}: <b style={{color:TEXT}}>{v.toFixed(2)}</b>
            <input type="range" min={-1} max={1} step={0.05} value={v} onChange={e=>s(+e.target.value)} style={{width:"100%",marginTop:4}} />
          </label>
        ))}
      </div>
      <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8,marginBottom:12}}>
        {pts.map(([x1,x2,y],i)=>{
          const p=predict(x1,x2), ok=p===y;
          return (<div key={i} style={{background:"#0a1628",border:`1px solid ${ok?GREEN:RED}44`,borderRadius:8,padding:10,textAlign:"center"}}>
            <div style={{fontSize:11,color:MUTED}}>({x1},{x2})</div>
            <div style={{fontSize:14,fontWeight:700,color:ok?GREEN:RED,marginTop:4}}>→ {p}</div>
            <div style={{fontSize:10,color:MUTED}}>true: {y} {ok?"✓":"✗"}</div>
          </div>);
        })}
      </div>
      <div style={{background:"#0a1628",border:`1px solid ${correct===4?GREEN:RED}`,borderRadius:8,padding:"10px 14px",textAlign:"center"}}>
        <span style={{color:correct===4?GREEN:RED,fontWeight:600}}>{correct}/4 correct</span>
        <span style={{color:MUTED,fontSize:12,marginLeft:8}}>({correct===4?"OR gate learned! 🎉":"adjust weights"})</span>
      </div>
    </div>
  );
}

// 13. ACTIVATION FUNCTIONS
function ActivationFunctions() {
  const [selected,setSelected]=useState("sigmoid");
  const fns={
    sigmoid:{fn:sigmoid,label:"σ(x) = 1/(1+e⁻ˣ)",col:GREEN,range:"(0, 1)"},
    relu:{fn:x=>Math.max(0,x),label:"ReLU(x) = max(0, x)",col:BLUE,range:"[0, ∞)"},
    tanh:{fn:tanh,label:"tanh(x)",col:YELLOW,range:"(-1, 1)"},
    leakyrelu:{fn:x=>x>0?x:0.1*x,label:"Leaky ReLU",col:PINK,range:"(-∞, ∞)"},
    softmax:{fn:x=>sigmoid(x*2),label:"Softmax (approx)",col:ACCENT,range:"(0, 1)"},
  };
  const canvasRef=useCanvas((ctx,W,H)=>{
    const pad=36;
    const tx=v=>pad+(v+3)/6*(W-pad*2), ty=v=>H/2-v*(H-pad*2)*0.38;
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER;ctx.lineWidth=0.5;
    ctx.beginPath();ctx.moveTo(pad,H/2);ctx.lineTo(W-pad,H/2);ctx.stroke();
    ctx.beginPath();ctx.moveTo(W/2,pad);ctx.lineTo(W/2,H-pad);ctx.stroke();
    for(let i=-2;i<=2;i++){
      if(i===0)continue;
      ctx.fillStyle=MUTED;ctx.font="9px sans-serif";ctx.textAlign="center";
      ctx.fillText(i,tx(i),H/2+12);
      ctx.fillText(i/2,(i>0?pad-22:W-pad+22),(H/2-i/2*(H-pad*2)*0.38));
    }
    Object.entries(fns).forEach(([key,{fn,col}])=>{
      const active=key===selected;
      ctx.beginPath();
      for(let i=0;i<=300;i++){
        const x=-3+i/300*6;
        const y=fn(x);
        i===0?ctx.moveTo(tx(x),ty(y)):ctx.lineTo(tx(x),ty(y));
      }
      ctx.strokeStyle=active?col:col+"33";ctx.lineWidth=active?2.5:1;ctx.stroke();
    });
  },[selected]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Activation functions introduce <b style={{color:TEXT}}>non-linearity</b> into neural networks. Without them, stacking layers is just one linear transform.</p>
      <div style={{display:"flex",gap:6,flexWrap:"wrap",marginBottom:12}}>
        {Object.entries(fns).map(([key,{col}])=>(
          <button key={key} onClick={()=>setSelected(key)}
            style={{padding:"5px 12px",borderRadius:999,border:`1px solid ${key===selected?col:BORDER}`,background:key===selected?col+"22":"transparent",color:key===selected?col:MUTED,fontSize:12,cursor:"pointer"}}>
            {key}
          </button>
        ))}
      </div>
      <canvas ref={canvasRef} style={{width:"100%",height:200,borderRadius:8,background:"#0a1628",marginBottom:10}} />
      <div style={{background:"#0a1628",borderRadius:8,padding:"10px 14px",display:"flex",gap:20,flexWrap:"wrap"}}>
        <span style={{fontSize:12,color:fns[selected].col,fontFamily:"monospace"}}>{fns[selected].label}</span>
        <span style={{fontSize:12,color:MUTED}}>Output range: <b style={{color:TEXT}}>{fns[selected].range}</b></span>
      </div>
    </div>
  );
}

// 14. BACKPROP
function Backprop() {
  const [lr,setLr]=useState(0.1);
  const [steps,setSteps]=useState(0);
  const [w,setW]=useState(2.0);
  const loss=w*w - 2*w + 1; // (w-1)^2, minimum at w=1
  const grad=2*w-2;

  const step=useCallback(()=>{
    setW(prev=>+(prev-lr*( 2*prev-2)).toFixed(4));
    setSteps(s=>s+1);
  },[lr]);

  const canvasRef=useCanvas((ctx,W,H)=>{
    const pad=36;
    const tx=v=>pad+(v+0.5)/4*(W-pad*2), ty=v=>H-pad-v*(H-pad*2)*0.6;
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER;ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){
      ctx.beginPath();ctx.moveTo(pad,ty(i*0.5));ctx.lineTo(W-pad,ty(i*0.5));ctx.stroke();
      ctx.fillStyle=MUTED;ctx.font="9px sans-serif";ctx.textAlign="right";
      ctx.fillText((i*0.5).toFixed(1),pad-4,ty(i*0.5)+3);
    }
    // loss curve
    ctx.beginPath();
    for(let i=0;i<=200;i++){
      const x=-0.5+i/200*4; const y=(x-1)**2;
      i===0?ctx.moveTo(tx(x),ty(y)):ctx.lineTo(tx(x),ty(y));
    }
    ctx.strokeStyle=ACCENT;ctx.lineWidth=2;ctx.stroke();
    // current point
    ctx.beginPath();ctx.arc(tx(w),ty(loss),7,0,Math.PI*2);
    ctx.fillStyle=GREEN;ctx.fill();ctx.strokeStyle="#fff";ctx.lineWidth=1.5;ctx.stroke();
    // gradient arrow
    const gx=w, gy=loss;
    const arrowLen=0.3*Math.sign(grad);
    ctx.beginPath();ctx.moveTo(tx(gx),ty(gy));ctx.lineTo(tx(gx+arrowLen),ty(gy));
    ctx.strokeStyle=RED;ctx.lineWidth=2;ctx.stroke();
    ctx.fillStyle=RED;ctx.font="10px sans-serif";ctx.textAlign="center";
    ctx.fillText("gradient",tx(gx),ty(gy)-12);
    ctx.fillStyle=MUTED;ctx.font="9px sans-serif";ctx.textAlign="center";
    ctx.fillText("L(w) = (w-1)²",W/2,H-8);
  },[w,loss,grad]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>Backprop computes gradients of the loss w.r.t. weights. Gradient descent then steps <b style={{color:TEXT}}>w ← w - lr × ∂L/∂w</b> to minimize loss.</p>
      <label style={{fontSize:12,color:MUTED}}>Learning rate: <b style={{color:TEXT}}>{lr}</b>
        <input type="range" min={0.01} max={0.5} step={0.01} value={lr} onChange={e=>setLr(+e.target.value)} style={{width:"100%",marginTop:4,marginBottom:12}} />
      </label>
      <canvas ref={canvasRef} style={{width:"100%",height:200,borderRadius:8,background:"#0a1628",marginBottom:10}} />
      <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8,marginBottom:10}}>
        {[["w",w.toFixed(3)],["Loss",loss.toFixed(4)],["Gradient",grad.toFixed(3)],["Steps",steps]].map(([l,v])=>(
          <div key={l} style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:10,textAlign:"center"}}>
            <div style={{fontSize:14,fontWeight:700,color:ACCENT}}>{v}</div>
            <div style={{fontSize:10,color:MUTED}}>{l}</div>
          </div>
        ))}
      </div>
      <div style={{display:"flex",gap:8}}>
        <button onClick={step} style={{flex:1,padding:"8px 0",background:CARD,border:`1px solid ${BORDER}`,borderRadius:6,color:TEXT,fontSize:12,cursor:"pointer"}}>Step</button>
        <button onClick={()=>{let i=0;const t=setInterval(()=>{step();if(++i>50||Math.abs(2*w-2)<0.001)clearInterval(t);},80);}} style={{flex:1,padding:"8px 0",background:CARD,border:`1px solid ${BORDER}`,borderRadius:6,color:TEXT,fontSize:12,cursor:"pointer"}}>▶ Run</button>
        <button onClick={()=>{setW(2.0);setSteps(0);}} style={{flex:1,padding:"8px 0",background:CARD,border:`1px solid ${BORDER}`,borderRadius:6,color:TEXT,fontSize:12,cursor:"pointer"}}>↺ Reset</button>
      </div>
    </div>
  );
}

// 15. CNN ARCHITECTURE
function CNNArchitecture() {
  const layers=[
    {name:"Input",shape:"32×32×3",color:BLUE,desc:"RGB image"},
    {name:"Conv2D",shape:"30×30×32",color:GREEN,desc:"32 filters 3×3"},
    {name:"ReLU",shape:"30×30×32",color:YELLOW,desc:"Activation"},
    {name:"MaxPool",shape:"15×15×32",color:ACCENT,desc:"2×2 pool"},
    {name:"Conv2D",shape:"13×13×64",color:GREEN,desc:"64 filters 3×3"},
    {name:"ReLU",shape:"13×13×64",color:YELLOW,desc:"Activation"},
    {name:"MaxPool",shape:"6×6×64",color:ACCENT,desc:"2×2 pool"},
    {name:"Flatten",shape:"2304",color:PINK,desc:"Unroll"},
    {name:"Dense",shape:"128",color:RED,desc:"FC layer"},
    {name:"Softmax",shape:"10",color:GREEN,desc:"Output classes"},
  ];
  const [hovered,setHovered]=useState(null);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>CNNs use <b style={{color:TEXT}}>convolutional layers</b> to extract local features, pooling to downsample, and dense layers for classification. Hover each layer!</p>
      <div style={{display:"flex",gap:4,flexWrap:"wrap",alignItems:"center",justifyContent:"center",marginBottom:12}}>
        {layers.map((l,i)=>(
          <div key={i} onMouseEnter={()=>setHovered(i)} onMouseLeave={()=>setHovered(null)}
            style={{background:"#0a1628",border:`1.5px solid ${hovered===i?l.color:BORDER}`,borderRadius:8,padding:"8px 10px",textAlign:"center",cursor:"default",transition:"border-color 0.15s",minWidth:64}}>
            <div style={{fontSize:11,fontWeight:600,color:l.color}}>{l.name}</div>
            <div style={{fontSize:9,color:MUTED,marginTop:2,fontFamily:"monospace"}}>{l.shape}</div>
          </div>
        ))}
      </div>
      {hovered!==null&&<div style={{background:"#0a1628",border:`1px solid ${layers[hovered].color}44`,borderRadius:8,padding:"12px 16px",fontSize:13}}>
        <b style={{color:layers[hovered].color}}>{layers[hovered].name}</b>
        <span style={{color:MUTED,marginLeft:8}}>— {layers[hovered].desc}</span>
        <span style={{color:MUTED,marginLeft:8}}>Output: </span>
        <span style={{color:TEXT,fontFamily:"monospace"}}>{layers[hovered].shape}</span>
      </div>}
      <div style={{marginTop:12,display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:8}}>
        {[["Feature Extraction","Conv + Pool layers detect edges, textures, shapes",BLUE],
          ["Spatial Hierarchy","Deeper layers capture complex patterns",GREEN],
          ["Parameter Sharing","Same filter applied across entire image",YELLOW]].map(([t,d,c])=>(
          <div key={t} style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:10}}>
            <div style={{fontSize:11,fontWeight:600,color:c,marginBottom:4}}>{t}</div>
            <div style={{fontSize:11,color:MUTED,lineHeight:1.5}}>{d}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// 16. CONFUSION MATRIX
function ConfusionMatrix() {
  const [tp,setTp]=useState(45);
  const [fp,setFp]=useState(8);
  const [fn,setFn]=useState(12);
  const [tn,setTn]=useState(35);
  const total=tp+fp+fn+tn;
  const acc=((tp+tn)/total*100).toFixed(1);
  const prec=(tp/(tp+fp)*100).toFixed(1);
  const rec=(tp/(tp+fn)*100).toFixed(1);
  const f1=(2*tp/(2*tp+fp+fn)*100).toFixed(1);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>The confusion matrix shows <b style={{color:TEXT}}>where your model makes mistakes</b>. Adjust values to see how metrics change.</p>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:8,maxWidth:320,margin:"0 auto 16px"}}>
        {[["TP (True Positive)",tp,setTp,GREEN],["FP (False Positive)",fp,setFp,RED],
          ["FN (False Negative)",fn,setFn,RED],["TN (True Negative)",tn,setTn,GREEN]].map(([l,v,s,c])=>(
          <div key={l} style={{background:"#0a1628",border:`2px solid ${c}44`,borderRadius:8,padding:12,textAlign:"center"}}>
            <div style={{fontSize:22,fontWeight:700,color:c}}>{v}</div>
            <div style={{fontSize:10,color:MUTED,marginBottom:6}}>{l}</div>
            <input type="range" min={1} max={60} value={v} onChange={e=>s(+e.target.value)} style={{width:"100%"}} />
          </div>
        ))}
      </div>
      <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8}}>
        {[["Accuracy",acc+"%",ACCENT],["Precision",prec+"%",GREEN],["Recall",rec+"%",BLUE],["F1 Score",f1+"%",YELLOW]].map(([l,v,c])=>(
          <div key={l} style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:"10px",textAlign:"center"}}>
            <div style={{fontSize:16,fontWeight:700,color:c}}>{v}</div>
            <div style={{fontSize:10,color:MUTED,marginTop:2}}>{l}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

// 17. ROC-AUC
function ROCAUC() {
  const [model,setModel]=useState("good");
  const models={
    good:{auc:0.92,pts:[[0,0],[0.05,0.55],[0.1,0.75],[0.2,0.88],[0.4,0.95],[0.7,0.98],[1,1]]},
    average:{auc:0.75,pts:[[0,0],[0.1,0.35],[0.2,0.55],[0.4,0.72],[0.6,0.84],[0.8,0.93],[1,1]]},
    poor:{auc:0.55,pts:[[0,0],[0.2,0.22],[0.4,0.45],[0.6,0.62],[0.8,0.78],[1,1]]},
    random:{auc:0.50,pts:[[0,0],[1,1]]},
  };
  const canvasRef=useCanvas((ctx,W,H)=>{
    const pad=40;
    const tx=v=>pad+v*(W-pad*2), ty=v=>H-pad-v*(H-pad*2);
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle=BORDER;ctx.lineWidth=0.5;
    for(let i=0;i<=4;i++){
      ctx.beginPath();ctx.moveTo(pad,ty(i*0.25));ctx.lineTo(W-pad,ty(i*0.25));ctx.stroke();
      ctx.beginPath();ctx.moveTo(tx(i*0.25),pad);ctx.lineTo(tx(i*0.25),H-pad);ctx.stroke();
      ctx.fillStyle=MUTED;ctx.font="9px sans-serif";ctx.textAlign="right";
      ctx.fillText((i*0.25).toFixed(2),pad-3,ty(i*0.25)+3);
    }
    ctx.fillStyle=MUTED;ctx.font="10px sans-serif";ctx.textAlign="center";
    ctx.fillText("False Positive Rate →",W/2,H-8);
    ctx.save();ctx.translate(12,H/2);ctx.rotate(-Math.PI/2);
    ctx.fillText("True Positive Rate",0,0);ctx.restore();
    // random
    ctx.beginPath();ctx.moveTo(tx(0),ty(0));ctx.lineTo(tx(1),ty(1));
    ctx.strokeStyle=MUTED+"66";ctx.lineWidth=1;ctx.setLineDash([5,3]);ctx.stroke();ctx.setLineDash([]);
    // model curve
    const {pts:p,auc}=models[model];
    ctx.beginPath();
    p.forEach(([x,y],i)=>i===0?ctx.moveTo(tx(x),ty(y)):ctx.lineTo(tx(x),ty(y)));
    ctx.strokeStyle=auc>0.85?GREEN:auc>0.65?YELLOW:RED;ctx.lineWidth=2.5;ctx.stroke();
    // fill under curve
    ctx.beginPath();
    p.forEach(([x,y],i)=>i===0?ctx.moveTo(tx(x),ty(y)):ctx.lineTo(tx(x),ty(y)));
    ctx.lineTo(tx(1),ty(0));ctx.lineTo(tx(0),ty(0));ctx.closePath();
    ctx.fillStyle=(auc>0.85?GREEN:auc>0.65?YELLOW:RED)+"22";ctx.fill();
    ctx.fillStyle=TEXT;ctx.font="bold 13px sans-serif";ctx.textAlign="center";
    ctx.fillText(`AUC = ${auc}`,W/2,ty(0.5));
  },[model]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>ROC curve plots TPR vs FPR at all thresholds. <b style={{color:TEXT}}>AUC = 1.0</b> is perfect, <b style={{color:TEXT}}>AUC = 0.5</b> is random guessing.</p>
      <div style={{display:"flex",gap:6,marginBottom:12}}>
        {Object.keys(models).map(m=>(
          <button key={m} onClick={()=>setModel(m)}
            style={{flex:1,padding:"6px 0",borderRadius:6,border:`1px solid ${m===model?ACCENT:BORDER}`,background:m===model?ACCENT+"22":"transparent",color:m===model?ACCENT:MUTED,fontSize:12,cursor:"pointer"}}>
            {m}
          </button>
        ))}
      </div>
      <canvas ref={canvasRef} style={{width:"100%",height:220,borderRadius:8,background:"#0a1628"}} />
    </div>
  );
}

// 18. BIAS-VARIANCE
function BiasVariance() {
  const [c,setC]=useState(5);
  const bias2=Math.max(0,0.9-c*0.09);
  const variance=Math.max(0,0.05+c*0.09);
  const total=bias2+variance+0.05;
  const state=c<=3?"Underfitting (High Bias)":c>=8?"Overfitting (High Variance)":"Balanced ✓";
  const stateColor=c<=3?RED:c>=8?YELLOW:GREEN;

  const canvasRef=useCanvas((ctx,W,H)=>{
    const pad={l:44,r:16,t:16,b:36};
    const cw=W-pad.l-pad.r,ch=H-pad.t-pad.b;
    ctx.clearRect(0,0,W,H);
    const xs=Array.from({length:100},(_,i)=>i/99);
    const b2=xs.map(x=>Math.max(0,0.9-x*10*0.09));
    const vv=xs.map(x=>Math.max(0,0.05+x*10*0.09));
    const tt=xs.map((_,i)=>b2[i]+vv[i]+0.05);
    const tx=v=>pad.l+v*cw, ty=v=>pad.t+ch-v*ch;
    ctx.strokeStyle=BORDER;ctx.lineWidth=0.5;
    for(let i=0;i<=5;i++){
      ctx.beginPath();ctx.moveTo(pad.l,ty(i/5));ctx.lineTo(W-pad.r,ty(i/5));ctx.stroke();
      ctx.fillStyle=MUTED;ctx.font="9px sans-serif";ctx.textAlign="right";
      ctx.fillText((i/5).toFixed(1),pad.l-4,ty(i/5)+3);
    }
    [[b2,RED,"Bias²"],[vv,BLUE,"Variance"],[tt,GREEN,"Total Error"]].forEach(([arr,col,lbl],li)=>{
      ctx.beginPath();
      arr.forEach((v,i)=>i===0?ctx.moveTo(tx(xs[i]),ty(v)):ctx.lineTo(tx(xs[i]),ty(v)));
      ctx.strokeStyle=col;ctx.lineWidth=li===2?2.5:2;ctx.setLineDash(li===2?[6,3]:[]);ctx.stroke();ctx.setLineDash([]);
    });
    // current position
    const cx2=Math.round((c-1)/9*99);
    ctx.beginPath();ctx.moveTo(tx(xs[cx2]),pad.t);ctx.lineTo(tx(xs[cx2]),pad.t+ch);
    ctx.strokeStyle="#ffffff33";ctx.lineWidth=1;ctx.setLineDash([4,3]);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle=MUTED;ctx.font="9px sans-serif";ctx.textAlign="center";
    ctx.fillText("Model Complexity →",W/2,H-4);
    const lx=W-pad.r-10;
    [[RED,"Bias²"],[BLUE,"Variance"],[GREEN,"Total"]].forEach(([c2,l],i)=>{
      ctx.fillStyle=c2;ctx.fillRect(lx-50,pad.t+8+i*14,12,2);
      ctx.fillStyle=MUTED;ctx.font="9px sans-serif";ctx.textAlign="left";
      ctx.fillText(l,lx-34,pad.t+12+i*14);
    });
  },[c]);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>The sweet spot minimizes <b style={{color:TEXT}}>total error = Bias² + Variance + irreducible noise</b>. Drag complexity to find the balance.</p>
      <label style={{fontSize:12,color:MUTED}}>Model complexity: <b style={{color:TEXT}}>{c}/10</b>
        <input type="range" min={1} max={10} value={c} onChange={e=>setC(+e.target.value)} style={{width:"100%",marginTop:4,marginBottom:12}} />
      </label>
      <canvas ref={canvasRef} style={{width:"100%",height:200,borderRadius:8,background:"#0a1628",marginBottom:10}} />
      <div style={{display:"grid",gridTemplateColumns:"repeat(4,1fr)",gap:8}}>
        {[["Bias²",(bias2*100).toFixed(0)+"%",RED],["Variance",(variance*100).toFixed(0)+"%",BLUE],["Total",(total*100).toFixed(0)+"%",GREEN],[state,"",stateColor]].map(([l,v,col],i)=>(
          <div key={i} style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:10,textAlign:"center"}}>
            {i<3?<><div style={{fontSize:16,fontWeight:700,color:col}}>{v}</div><div style={{fontSize:10,color:MUTED,marginTop:2}}>{l}</div></>
            :<div style={{fontSize:11,fontWeight:600,color:col,lineHeight:1.4}}>{l}</div>}
          </div>
        ))}
      </div>
    </div>
  );
}

// 19. CROSS VALIDATION
function CrossValidation() {
  const [k,setK]=useState(5);
  const [active,setActive]=useState(0);
  const folds=Array.from({length:k},(_,i)=>i);
  const scores=[0.91,0.88,0.93,0.87,0.90,0.92,0.89,0.94,0.86,0.91];
  const kScores=scores.slice(0,k);
  const mean=(kScores.reduce((a,b)=>a+b,0)/k*100).toFixed(1);
  const std=(Math.sqrt(kScores.reduce((a,b)=>a+(b-kScores.reduce((a2,b2)=>a2+b2,0)/k)**2,0)/k)*100).toFixed(1);

  return (
    <div>
      <p style={{fontSize:13,color:MUTED,marginBottom:16,lineHeight:1.7}}>K-Fold CV splits data into K folds, trains on K-1 and validates on 1, rotating each time. Gives a <b style={{color:TEXT}}>reliable estimate of generalization</b>.</p>
      <label style={{fontSize:12,color:MUTED}}>K folds: <b style={{color:TEXT}}>{k}</b>
        <input type="range" min={2} max={10} value={k} onChange={e=>{setK(+e.target.value);setActive(0);}} style={{width:"100%",marginTop:4,marginBottom:16}} />
      </label>
      <div style={{display:"flex",gap:4,marginBottom:12}}>
        {folds.map(i=>(
          <div key={i} onClick={()=>setActive(i)}
            style={{flex:1,height:40,borderRadius:6,border:`1.5px solid ${i===active?ACCENT:BORDER}`,background:i===active?"#0a1628":CARD,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center",cursor:"pointer",transition:"all 0.15s"}}>
            <div style={{fontSize:9,color:i===active?YELLOW:MUTED,fontWeight:600}}>F{i+1}</div>
            <div style={{fontSize:9,color:i===active?GREEN:MUTED}}>{i===active?"✓ Val":"Train"}</div>
          </div>
        ))}
      </div>
      <div style={{background:"#0a1628",borderRadius:8,padding:12,marginBottom:12}}>
        <div style={{fontSize:12,color:MUTED,marginBottom:8}}>Fold {active+1} result: <b style={{color:GREEN}}>Acc = {(kScores[active]*100).toFixed(0)}%</b></div>
        <div style={{display:"flex",gap:4,flexWrap:"wrap"}}>
          {kScores.map((s,i)=>(
            <div key={i} style={{padding:"4px 10px",borderRadius:6,background:i===active?GREEN+"22":CARD,border:`1px solid ${i===active?GREEN:BORDER}`,fontSize:11,color:i===active?GREEN:MUTED}}>
              {(s*100).toFixed(0)}%
            </div>
          ))}
        </div>
      </div>
      <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:8}}>
        <div style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:10,textAlign:"center"}}>
          <div style={{fontSize:18,fontWeight:700,color:ACCENT}}>{mean}%</div>
          <div style={{fontSize:10,color:MUTED}}>Mean CV Score</div>
        </div>
        <div style={{background:"#0a1628",border:`1px solid ${BORDER}`,borderRadius:8,padding:10,textAlign:"center"}}>
          <div style={{fontSize:18,fontWeight:700,color:YELLOW}}>±{std}%</div>
          <div style={{fontSize:10,color:MUTED}}>Std Deviation</div>
        </div>
      </div>
    </div>
  );
}

// ─── COMPONENT MAP ────────────────────────────────────────────────────────────
const COMPONENTS = {
  linreg: LinearRegression,
  logreg: LogisticReg,
  knn: KNN,
  svm: SVM,
  dtree: DecisionTree,
  rfforest: RandomForest,
  naive: NaiveBayes,
  kmeans: KMeans,
  dbscan: DBSCAN,
  pca: PCA,
  hier: Hierarchical,
  perceptron: Perceptron,
  activation: ActivationFunctions,
  backprop: Backprop,
  cnn: CNNArchitecture,
  confmat: ConfusionMatrix,
  rocauc: ROCAUC,
  biasvar: BiasVariance,
  crossval: CrossValidation,
};

// ─── MAIN APP ─────────────────────────────────────────────────────────────────
export default function MLConceptExplainer() {
  const [activeCat, setActiveCat] = useState("supervised");
  const [activeAlgo, setActiveAlgo] = useState("linreg");
  const ActiveComponent = COMPONENTS[activeAlgo] || (() => <div style={{color:MUTED}}>Coming soon</div>);

  return (
    <div style={{background:BG,color:TEXT,minHeight:"100vh",fontFamily:"'Inter','Segoe UI',system-ui,sans-serif"}}>
      <style>{`
        *{box-sizing:border-box;margin:0;padding:0}
        input[type=range]{accent-color:${ACCENT};cursor:pointer}
        button{font-family:inherit;transition:all 0.15s}
        ::-webkit-scrollbar{width:4px;height:4px}
        ::-webkit-scrollbar-track{background:${BG}}
        ::-webkit-scrollbar-thumb{background:${BORDER};border-radius:99px}
      `}</style>

      {/* HEADER */}
      <div style={{borderBottom:`1px solid ${BORDER}`,padding:"16px 20px",display:"flex",alignItems:"center",gap:12,position:"sticky",top:0,background:BG,zIndex:10}}>
        <span style={{fontSize:20}}>🧠</span>
        <div>
          <div style={{fontSize:15,fontWeight:700,color:TEXT}}>ML Concept Explainer</div>
          <div style={{fontSize:11,color:MUTED}}>19 interactive algorithms · Aastha Choudhary · NIT Hamirpur</div>
        </div>
      </div>

      <div style={{display:"flex",height:"calc(100vh - 57px)"}}>
        {/* SIDEBAR */}
        <div style={{width:200,borderRight:`1px solid ${BORDER}`,overflowY:"auto",flexShrink:0,padding:"12px 0"}}>
          {CATEGORIES.map(cat=>(
            <div key={cat.id}>
              <div style={{padding:"6px 14px",fontSize:10,letterSpacing:"0.12em",textTransform:"uppercase",color:activeCat===cat.id?ACCENT:MUTED,fontWeight:600,cursor:"pointer",display:"flex",alignItems:"center",gap:6}}
                onClick={()=>{setActiveCat(cat.id);setActiveAlgo(ALGOS[cat.id][0].id);}}>
                <span>{cat.emoji}</span>{cat.label}
              </div>
              {activeCat===cat.id&&ALGOS[cat.id].map(algo=>(
                <div key={algo.id} onClick={()=>setActiveAlgo(algo.id)}
                  style={{padding:"7px 14px 7px 28px",fontSize:12,color:activeAlgo===algo.id?TEXT:MUTED,background:activeAlgo===algo.id?CARD:"transparent",borderLeft:`2px solid ${activeAlgo===algo.id?ACCENT:"transparent"}`,cursor:"pointer",transition:"all 0.15s"}}>
                  {algo.label}
                </div>
              ))}
            </div>
          ))}
        </div>

        {/* CONTENT */}
        <div style={{flex:1,overflowY:"auto",padding:"20px 24px"}}>
          <div style={{maxWidth:720}}>
            <div style={{marginBottom:20}}>
              <div style={{fontSize:11,color:ACCENT,letterSpacing:"0.14em",textTransform:"uppercase",marginBottom:6}}>
                {CATEGORIES.find(c=>c.id===activeCat)?.label}
              </div>
              <h2 style={{fontSize:22,fontWeight:700,color:TEXT}}>
                {ALGOS[activeCat]?.find(a=>a.id===activeAlgo)?.label}
              </h2>
              <div style={{width:32,height:2,background:`linear-gradient(90deg,${ACCENT},${ACCENT2})`,borderRadius:99,marginTop:10}} />
            </div>
            <div style={{background:CARD,border:`1px solid ${BORDER}`,borderRadius:12,padding:20}}>
              <ActiveComponent />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
