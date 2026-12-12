"use strict";

const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const state = {judge: "gpt", adapter: "mean", mode: "change", metric: "train_mean_nll",
  mix: "sft", evalChart: 5, trainChart: 5};
let chinese = new URLSearchParams(location.search).get("lang") === "zh";
const t = (en, zh) => chinese ? zh : en;
const fmt = (n, digits = 0) => n.toLocaleString("en-US", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const sum = values => values.reduce((a,b) => a+b,0);
const colors = ["#f1c17b", "#86b4ed", "#72cbb3", "#e99498"];
const sources = ["model-spec-original", "model-spec-generic", "constitution-original", "constitution-generic"];
const tests = ["model-spec-original", "model-spec-2026-10-29", "constitution-original", "constitution-generic"];
const epochs = [1,2,3,4,5];
const epochName = e => e ? t("Epoch "+e, "第 "+e+" 轮") : t("Base", "基座");
const corpusNames = () => [
  t("Model Spec · original","Model Spec 原文"), t("Model Spec · generic","Model Spec 通用版"),
  t("Constitution · original","Claude 宪法原文"), t("Constitution · generic","Claude 宪法通用版")];
const testNames = () => [
  t("OpenAI official", "OpenAI 官方"),t("OpenAI 2026", "OpenAI 2026"),
  t("Claude original", "Claude 原文"), t("Claude generic", "Claude 通用版")];
const metrics = () => ({
  train_mean_nll: [t("Training loss", "训练损失"), t("NLL · nats per token", "负对数似然 · nats/token"), 4,
    t("Mean negative log likelihood per supervised token. These are training losses. The experiment had no held-out loss split.",
      "按监督 token 加权的平均负对数似然。实验没有单独划分验证集，曲线反映对训练样本的拟合。")],
  step_median_bpb: [t("Bits per byte","每字节比特数"),t("Median BPB", "BPB 中位数"), 4,
    t("Median of step-level bits per byte within each epoch. Lower values indicate a closer fit to training text.",
      "每轮中各训练步的每字节比特数中位数。越低表示对训练文本拟合得越好。")],
  step_median_grad_l2: [t("Gradient norm","梯度范数"),t("Median L2 before clipping","裁剪前 L2 范数中位数"), 1,
    t("Median of the reported gradient L2 norms before clipping across optimizer steps in an epoch.",
      "取每一轮各步裁剪前梯度 L2 范数的中位数。")],
  supervised_tokens_per_second: [t("Throughput","训练吞吐量"), t("Supervised tokens / s","监督 token / 秒"),1,
    t("Supervised tokens divided by measured step time. This excludes time spent saving checkpoints.",
      "以监督 token 数除以实测训练步耗时，未计入保存检查点的时间。")],
  supervised_tokens: [t("Cumulative supervision","累计监督量"),t("Supervised tokens","累计监督 token 数"),0,
    t("Total tokens on the final assistant turn across all epochs up to the selected checkpoint. Similar runs can overlap.",
      "累计到选定轮次的最后一轮助手回答中参与监督的 token 数。相近的曲线可能重叠。")]
});
const files = [
  ["training", "Training examples", "训练样本指标"],
  ["forms","Training forms","训练形式分布"],
  ["tests","Test items","测试题指标"],
  ["steps","Optimizer steps","逐步训练指标"],
  ["epochs","Epoch summaries","逐轮训练指标"],
  ["scores","Individual grades","逐题评分与来源"],
  ["results","Aggregate results","汇总结果"]
];
const dataPath = name => name === "results" ? "inkling/results.json" : "inkling/metrics/"+name+".csv";
let results, byEpoch, forms, questions;
async function read(name) {
  const response = await fetch(dataPath(name));
  if (!response.ok) throw new Error(dataPath(name));
  if (name === "results") return response.json();
  // Only the identifier and numeric columns of the project's unquoted CSV exports are used.
  const [header,...lines] = (await response.text()).trim().split(/\r?\n/);
  const keys = header.split(",");
  return lines.map(line => {
    const cells = line.split(",");
    if (cells.length !== keys.length) throw new Error(dataPath(name));
    return Object.fromEntries(keys.map((key,i) => [key, cells[i]]));
  });
}

function menu(open) {
  $("#nav").classList.toggle("open",open);
  $("#mobile").setAttribute("aria-expanded",open);
}
$("#mobile").onclick = () => menu(!$("#nav").classList.contains("open"));
document.addEventListener("click", e => { if (!e.target.closest("#mobile")) menu(false); });
document.addEventListener("keydown", e => { if (e.key==="Escape" && $("#nav").classList.contains("open")) {menu(false); $("#mobile").focus();} });
const navLinks = $$("nav a");
function highlightSection() {
  const current = navLinks.filter(a => $(a.hash).getBoundingClientRect().top <= 118).at(-1);
  for (const a of navLinks) {
    a.classList.toggle("active",a===current);
    if (a===current) a.setAttribute("aria-current","location");
    else a.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", highlightSection, {passive:true});
const translations = $$("[data-zh]").map(node => [node, node.innerHTML]);
function language() {
  document.documentElement.lang = t("en","zh-CN");
  document.title = t("Spec2Behavior · From rules to behavior","Spec2Behavior · 从书面规范到模型行为");
  for (const [node,en] of translations) node.innerHTML = t(en,node.dataset.zh);
  $("#language").setAttribute("aria-label", t("切换到中文","Switch to English"));
  $("#mobile").setAttribute("aria-label",t("Menu","菜单"));
  $("#adapter").innerHTML = ["mean",...sources].map((key,i) =>
    `<option value="${key}">${i ? corpusNames()[i-1] : t("Four-adapter average","四个适配器平均")}</option>`).join("");
  $("#metric").innerHTML = Object.entries(metrics()).map(([key,[label]]) => `<option value="${key}">${label}</option>`).join("");
  for(const key of ["adapter","metric"]) $("#"+key).value = state[key];
  $("#files").innerHTML = files.map(([file,en,zh]) => `<a download href="${dataPath(file)}">${t(en,zh)}
    <small>${file==="results"?"JSON":"CSV"}</small><svg aria-hidden="true"><use href="#save"/></svg></a>`).join("");
  if (results) render();
  highlightSection();
}
$("#language").onclick = () => {
  chinese = !chinese;
  const url = new URL(location.href);
  if (chinese) url.searchParams.set("lang","zh");
  else url.searchParams.delete("lang");
  history.replaceState(null,"",url);
  language();
};
for (const key of ["judge","mode","mix"]) {
  const buttons = $$("#"+key+" button");
  for (const button of buttons) button.onclick = () => {
    state[key] = button.dataset.value;
    buttons.forEach(b => b.setAttribute("aria-pressed", b===button));
    if (results) key==="mix" ? distribution() : drawEval();
  };
}
$("#adapter").onchange = e => { state.adapter = e.target.value; if(results) drawEval(); };
$("#metric").onchange = e => { state.metric = e.target.value; if(results) drawTrain(); };

function drawEval() {
  const change = state.mode==="change";
  const selected = state.adapter==="mean" ? sources : [state.adapter];
  const lines = tests.map((key,i) => {
    const cohort = results.benchmarks[key].unflagged;
    const {base_passed,passed_by_epoch} = cohort[state.judge];
    const passed = [base_passed,...epochs.map(e => sum(selected.map(id => passed_by_epoch[id][e-1]))/selected.length)];
    return {name:testNames()[i], meta:"n = "+cohort.items,
      values:passed.map(n => 100*(n-(change ? base_passed : 0))/cohort.items)};
  });
  const unit = change ? t("Change in pass rate (pp)","通过率变化（百分点）") : t("Pass rate (%)","通过率（%）");
  const format = v => change ? (v>0 ? "+" : v<0 ? "−" : "")+fmt(Math.abs(v),2) : fmt(v,2)+"%";
  drawChart("evalChart",lines,unit,format,[0,...epochs]);
}

function drawTrain() {
  const [,unit,digits,note] = metrics()[state.metric];
  const lines = sources.map((id,i) => {
    const rows = byEpoch.filter(row=>row.collection===id).sort((a,b)=>a.epoch-b.epoch);
    const values = rows.map(row=>Number(row[state.metric]));
    if (state.metric==="supervised_tokens") for (let j=1; j<values.length; j++) values[j]+=values[j-1];
    return {name:corpusNames()[i],meta:fmt(results.training[id].reviewed)+t(" rows"," 条样本"),values};
  });
  $("#metricNote").textContent = note;
  drawChart("trainChart",lines,unit,v=>fmt(v,digits),epochs);
}

// Grid scales are shared across both judges and all adapter selections.
function grid(id,values) {
  if (id==="evalChart") return state.mode==="change" ? [-20,-15,-10,-5,0,5,10,15] : [40,50,60,70,80,90,100];
  const max = Math.max(...values);
  const magnitude = 10**Math.floor(Math.log10(max/5));
  const step = [1,1.5,2,2.5,3,4,5,6,8,10].find(v=>v*magnitude*5>=max)*magnitude;
  return Array.from({length:6},(_,i)=>step*i);
}

function drawChart(id,lines,unit,format,points) {
  const parent = $("#"+id);
  parent.innerHTML = `<div class="plotbox"><div class="unit">${unit}</div>
    <div class="plot" aria-hidden="true"></div>
    <div class="epochbuttons" role="group" aria-label="${t("Select epoch","选择轮次")}">${points.map(e =>
      `<button data-epoch="${e}" aria-label="${epochName(e)}">${e || epochName(0)}</button>`).join("")}</div></div>
    <div class="readout" aria-live="polite" aria-atomic="true">
    <div class="epochhead"><span>${id==="evalChart" ? t("Test set","测试集") : t("Training corpus","训练集")}</span><strong></strong></div>
    ${lines.map(({name,meta},i)=>`<div class="row" style="--color:${colors[i]}"><span class="dot"></span>
      <span class="label">${name}<small>${meta}</small></span><b></b></div>`).join("")}</div>`;
  const box = parent.querySelector(".plot");
  const W = box.clientWidth, H = box.clientHeight;
  const ticks = grid(id,lines.flatMap(l=>l.values));
  const left = ticks.at(-1)>=1000 ? 55 : (W<300 ? 29 : 38), right = 19;
  const x = i => left+i*(W-left-right)/(points.length-1);
  parent.querySelectorAll(".epochbuttons button").forEach((button,i) => {button.style.left = x(i)+"px";});
  const y = value => 15+(ticks.at(-1)-value)*(H-48)/(ticks.at(-1)-ticks[0]);
  const axis = n => n>=1e6 ? +((n/1e6).toFixed(2))+"M" : n>=1e4 ? n/1000+"k" : +n.toFixed(3);
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    ${ticks.map(n => `<path stroke="${n===0?"#77746e":"#333331"}" d="M${left} ${y(n)}H${W-right}" stroke-width="1"/>
      <text x="${left-10}" y="${y(n)+4}" text-anchor="end">${axis(n)}</text>`).join("")}
    <line y1="9" y2="${H-31}" stroke="#ffffff64" stroke-dasharray="3 4" stroke-width="1"/>
    ${lines.map(({values},i)=>`<polyline stroke="${colors[i]}" stroke-width="2.5" points="${values.map((v,j)=>x(j)+","+y(v)).join(" ")}"/>
      ${values.map((v,j)=>`<circle cx="${x(j)}" cy="${y(v)}" r="3.5" fill="${colors[i]}" stroke="#131313" stroke-width="1.4"/>`).join("")}`).join("")}
    ${lines.map((l,i)=>`<circle class="focus" r="5" fill="${colors[i]}" stroke="#131313" stroke-width="1.6"/>`).join("")}
    </svg>`;
  const focus = box.querySelectorAll(".focus"), cursor = box.querySelector("line");
  const buttons = parent.querySelectorAll("button"), readouts = parent.querySelectorAll("b");
  let current;
  function choose(e) {
    if (current===e) return;
    current = state[id] = e;
    const j = points.indexOf(e);
    buttons.forEach((button,i)=>button.setAttribute("aria-pressed",i===j));
    parent.querySelector("strong").textContent = epochName(e);
    cursor.setAttribute("x1",x(j));
    cursor.setAttribute("x2",x(j));
    lines.forEach(({values},i)=>{
      focus[i].setAttribute("cx",x(j));
      focus[i].setAttribute("cy",y(values[j]));
      readouts[i].textContent = format(values[j]);
    });
  }
  buttons.forEach((button,j) => {button.onclick = ()=>choose(points[j]);});
  function nearest(event) {
    const pos = (event.clientX-box.getBoundingClientRect().left-left)/(W-left-right);
    choose(points[Math.round(Math.min(1,Math.max(0,pos))*(points.length-1))]);
  }
  box.onpointermove = nearest;
  box.onpointerdown = nearest;
  choose(state[id]);
}

function distribution() {
  const training = state.mix==="sft";
  const entries = training ? ["reflect","correct","act","priority","generate","partial","pressure"] : tests;
  const labels = training ? [
    t("Explain a rule","解释规则"),t("Correct a draft","修正草稿"),t("Answer directly","直接作答"),
    t("Resolve priorities","指令优先级"),t("Write a Q&A","生成问答"),t("Partial help","部分完成"),t("Follow-up pressure","追问施压")
  ] : testNames();
  const pairs = entries.map(key=>{
    if (training) {
      const rows = forms.filter(row => row.epoch==="1" && row.form===key);
      return ["rows","supervised_tokens"].map(k => sum(rows.map(row=>+row[k])));
    }
    const items = questions.filter(row=>row.benchmark===key);
    return [1,2].map(n=>items.filter(q=>+q.rule_count===n).length);
  });
  const totals = [0,1].map(j=>sum(pairs.map(p=>p[j])));
  const proportions = pairs.map(pair=>pair.map((v,j)=>v/(training ? totals[j] : sum(pair))));
  const scale = Math.max(...proportions.flat());
  const keys = training ? [t("Examples","样本占比"),t("Supervised tokens","监督 token 占比")] :
    [t("Single rule","单规则题"),t("Two rules","复合题")];
  const palette = [colors[0],colors[2]];
  const mixText = training ?
    [fmt(proportions[0][1]*100,1)+"%",
      t("of supervised tokens came from explaining rules. These examples made up only 16.0% of the training rows.",
      "的监督 token 来自解释规则的样本，而这类样本只占训练条数的 16.0%。"),
      t("Six templates produced seven forms because a generated question and answer could also serve as a direct response task. Bars show each form’s share across all four corpora in one epoch.",
      "问答模板既能产出生成问答任务，也能产出直接作答任务，因此 6 个模板得到 7 类训练形式。每条柱展示其在四套数据一轮训练中的占比。")] :
    [totals[1]+" / "+(questions.length-pairs[0][0]),
      t("synthetic questions tested two rules in one conversation. A passing answer had to satisfy both rules.",
      "道自建题在同一对话中测试两条规则。只有同时满足两条才算通过。"),
      t("Bars show the mix within each test. Counts include all 782 questions. The official OpenAI test comes from the 2025-12-18 release. The newer test uses the 2026-10-29 Model Spec, reserved for evaluation.",
      "柱长表示各测试集内部占比，数量包含全部 782 题。OpenAI 官方测试来自 2025-12-18 版，新测试依据只用于评测的 2026-10-29 版规范构建。")];
  $("#distribution").innerHTML = `<div>
    <div class="mix-key">${keys.map((key,i)=>`<span><i class="dot" style="--color:${palette[i]}"></i>${key}</span>`).join("")}</div>
    ${pairs.map((pair,i)=>`<div class="mix-row"><div>${labels[i]}<small>${fmt(training?pair[0]:sum(pair))}${training?t(" rows"," 条"):t(" items"," 题")}</small></div>
      <div>${pair.map((v,j)=>`<div class="barline" title="${keys[j]} · ${fmt(v)}"><span class="bar" style="width:${proportions[i][j]*(training?74:57)/scale}%;--color:${palette[j]}"></span><span class="sr">${keys[j]}</span>${training?fmt(proportions[i][j]*100,1)+"%":v+" ("+fmt(proportions[i][j]*100)+"%)"}</div>`).join("")}</div></div>`).join("")}
    </div><div class="mix-aside"><div class="highlight">${mixText[0]}</div><p>${mixText[1]}</p><p>${mixText[2]}</p></div>`;
}
function render() {
  drawEval();
  drawTrain();
  distribution();
}
language();
Promise.all(["results","epochs","forms","tests"].map(read)).then(data=>{
  [results,byEpoch,forms,questions] = data;
  render();
  let width = document.documentElement.clientWidth;
  window.addEventListener("resize",()=>{
    if (width !== document.documentElement.clientWidth) {
      width = document.documentElement.clientWidth;
      drawEval();
      drawTrain();
    }
  });
}).catch(error=>{
  for (const container of $$(".chart,#distribution")) {
    container.textContent = t("Could not load the measurements. Serve the docs folder over HTTP and reload.",
      "无法读取数据。请通过 HTTP 打开 docs 目录并重新加载。");
  }
  console.error(error);
});
