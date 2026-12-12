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
    t("Lower loss means the model got better at predicting the training answers. We measured mean negative log likelihood on the final assistant turn. We did not track validation loss.",
      "损失越低，模型越能预测训练样本中的回答。这里只计算最后一轮助手回答的平均负对数似然，没有另算验证集损失。")],
  step_median_bpb: [t("Bits per byte","每字节比特数"),t("Median BPB", "BPB 中位数"), 4,
    t("How many bits does the model need to encode a byte of the training answer? Each point is the median across steps in one epoch.",
      "模型表示训练答案里的一个字节，平均需要多少比特？图中每个点取这一轮所有训练步的中位数。")],
  step_median_grad_l2: [t("Gradient norm","梯度范数"),t("Median L2 before clipping","裁剪前 L2 范数中位数"), 1,
    t("Each point shows the median gradient norm for an epoch, measured before clipping.",
      "取每一轮各步裁剪前梯度 L2 范数的中位数。")],
  supervised_tokens_per_second: [t("Throughput","训练吞吐量"), t("Supervised tokens / s","监督 token / 秒"),1,
    t("Supervised tokens divided by measured step time. This excludes time spent saving checkpoints.",
      "以监督 token 数除以实测训练步耗时，未计入保存检查点的时间。")],
  supervised_tokens: [t("Cumulative supervision","累计监督量"),t("Supervised tokens","累计监督 token 数"),0,
    t("Each point counts all tokens used to compute loss through that epoch. Only the final assistant reply in each conversation contributes.",
      "从训练开始到这一轮结束，累计有多少个 token 参与了损失计算？每条对话只计最后一次助手回答。")]
});
const files = [
  ["training", "Per-example training metrics", "逐条训练指标"],
  ["forms","Examples by task","各类任务的样本与损失"],
  ["tests","Test item index","测试题索引"],
  ["steps","Metrics by training step","每步训练指标"],
  ["epochs","Epoch summaries","逐轮训练指标"],
  ["scores","Scores and sources","逐题评分与来源"],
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
    `<option value="${key}">${i ? corpusNames()[i-1] : t("Average of all four runs","四组训练的平均值")}</option>`).join("");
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
    t("Resolve conflicts","处理指令冲突"),t("Write a Q&A","生成问答"),t("Answer in part","完成允许的部分"),t("Handle pushback","应对追问")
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
      t("of supervised tokens went to explaining rules. These longer replies made up just 16.0% of examples.",
      "这是解释规则所占的监督 token 比例。这类练习只占样本的 16.0%，但回答往往更长。"),
      t("Gold counts examples. Green counts tokens in the final assistant replies, the only text we used to compute loss. Both pool the four datasets for one epoch.",
      "金色按样本条数算，绿色按回答中的 token 数算。每条对话里，只有助手最后一次回答参与损失计算。这里合并统计四个训练集的一轮数据。")] :
    [totals[1]+" / "+(questions.length-pairs[0][0]),
      t("of our new questions test two rules at once. The answer has to satisfy both to pass.",
      "超过六成的自建题在同一场景下考两条规则。两条都满足，才算通过。"),
      t("The 587 official questions come from OpenAI. We wrote a second set from the October 2026 Model Spec and two sets from the Claude Constitution. Bars show the share within each test, before overlap checks.",
      "587 道官方题来自 OpenAI。其余三套题分别根据 2026 年 10 月版 Model Spec、Claude 宪法原文和通用版编写。图中按各套题的总数计算比例，包含后来计分时排除的 4 道题。")];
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
    container.textContent = t("The chart data didn’t load. Reload this page or use the downloads below.",
      "图表数据加载失败。请刷新页面，也可以在下方下载数据。");
  }
  console.error(error);
});
