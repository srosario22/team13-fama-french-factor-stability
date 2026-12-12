(() => {
'use strict';
const names={BusEq:'Business Equipment',Shops:'Shops',NoDur:'Nondurables',Hlth:'Healthcare',Enrgy:'Energy',Money:'Finance'};
const colors={BusEq:'#1565c0',Shops:'#42a5f5',NoDur:'#267d38',Hlth:'#73b66b',Enrgy:'#c62828',Money:'#e87619'};
const shortNames={BusEq:'BusEq',Shops:'Shops',NoDur:'NoDur',Hlth:'Hlth',Enrgy:'Enrgy',Money:'Money'};
const shortIndustry=Object.fromEntries(Object.entries(names).map(([k,v])=>[v,shortNames[k]]));
const stageColors={'2010–2014':'#657985','2015–2019':'#245d99','2020–2024':'#bd3737','2020–2021':'#2776c9','2022–2024':'#e67d28','Pooled 2020–2024':'#3b4650'};
const modelColors={'Static CAPM':'#657785','Static FF3':'#2866a3','Static FF5':'#bc3537','Ridge FF5 (L2)':'#8556a1','Rolling 60m CAPM':'#d88d3e','Rolling 60m FF3':'#38a0be','Rolling 60m FF5':'#31834f'};
const seriesColor=(n,f)=>stageColors[n]||modelColors[n]||f||'#637784';
const dashes={BusEq:'solid',Shops:'solid',NoDur:'solid',Hlth:'dash',Enrgy:'dash',Money:'dot'};
const factors=['Mkt-RF','SMB','HML','RMW','CMA'];
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text)e.textContent=text;return e};
function init(host){
 const id=host.dataset.chart, spec=window.team13Charts?.[id]; if(!spec||!window.Plotly)return;
 const fig=host.closest('figure'), original=fig.querySelector('.original-figure'), originalLink=fig.querySelector('.original-link');
 const controls=el('div','inline-controls'), chips=el('div','series-controls'), graph=el('div','inline-plot');
 const headerInfo = {"figure-s1":["Business Equipment: CMA Relationship","2015–2019 versus 2020–2024 · Partial regression relationship"],"figure-1":["Market Beta Stability Across Three Stages","Static stage estimates and rolling 60-month trajectory"],"figure-2":["FF5 Exposures and Fit Across Research Stages","2010–2014 · 2015–2019 · 2020–2024"],"figure-3":["Industry Wealth and Volatility",""],"figure-4a":["Rolling FF5 Factor Sensitivities","60-month estimation windows · 2015–2024"],"figure-4b":["Rolling FF5 Explanatory Power","Relative to the retrospective pre-COVID baseline"],"figure-5":["Held-Out Conditional Model Performance","Evaluation window: 2020–2024"],"figure-6":["Structural Break Shifts & Multicollinearity Diagnostics",""],"figure-7":["Within-Stress Factor Rotations","2020–2021 versus 2022–2024, relative to pooled Stage 3 estimates"]}[id];
 if(headerInfo){const heading=el('div','chart-heading');heading.append(el('div','chart-heading-title',headerInfo[0]));if(headerInfo[1])heading.append(el('div','chart-heading-subtitle',headerInfo[1]));host.append(heading);}
 host.append(controls,chips,graph);const dual=id==='figure-3', small=['figure-1','figure-4a','figure-4b'].includes(id); let metric=0, chosen, groups, selection, traceSelection, busy=Promise.resolve();
 const select=el('select','metric-select'); select.setAttribute('aria-label','Select statistic or factor');
 if(spec.metrics.length>1&&!dual){const label=el('label','metric-label','View: ');spec.metrics.forEach((m,i)=>{let o=el('option','',m.title);o.value=i;select.append(o)});label.append(select);controls.append(label);}
 const reset=el('button','chart-reset','Reset view');reset.type='button';controls.append(reset); if(originalLink){controls.append(originalLink);originalLink.hidden=false;originalLink.addEventListener('click',e=>{e.preventDefault();original.querySelector('.figure-expand').click();});}
 const m=()=>spec.metrics[metric];
 function groupInfo(){const ts=m().traces; if(ts.some(t=>Object.hasOwn(names,t.meta)))return {kind:'industry',keys:Object.keys(names),labels:names};if(ts.some(t=>t.meta==='categorical'))return {kind:'category',keys:Object.keys(names),labels:names};if(ts.some(t=>t.meta==='factor'))return {kind:'factor',keys:factors,labels:Object.fromEntries(factors.map(f=>[f,f]))};const visible=ts.filter(t=>t.showlegend!==false);return {kind:'trace',keys:visible.map(t=>t.legendgroup??t.name),labels:Object.fromEntries(visible.map(t=>[t.legendgroup??t.name,t.name]))};}
 function buildChips(){groups=groupInfo(); selection=new Set(groups.keys);  traceSelection=new Set(m().traces.filter(t=>t.showlegend!==false).map(t=>t.name)); chips.replaceChildren();
   function addRow(keys,labels,set,getColor,label,cls){const row=el('div','chip-row '+(cls||''));row.setAttribute('role','group');row.setAttribute('aria-label',label);if(label){row.append(el('span','chip-label',label+':'));} const buttons=[];
    function sync(){buttons.forEach(([b,k])=>{const on=set.has(k);b.setAttribute('aria-pressed',String(on));b.classList.toggle('inactive',!on);});}
    for(const key of keys){const b=el('button','series-chip');b.type='button';b.title='Toggle '+labels[key];b.setAttribute('aria-label','Toggle '+labels[key]);const swatch=el('span','series-swatch');swatch.style.background=getColor(key);b.append(swatch,document.createTextNode(groups.kind==='industry'||(groups.kind==='category'&&shortNames[key])?shortNames[key]:labels[key]));b.addEventListener('click',()=>{if(set.has(key)){if(set.size===1)return;set.delete(key);}else set.add(key);sync();draw();});b.addEventListener('dblclick',()=>{set.clear();set.add(key);sync();draw();});buttons.push([b,key]);row.append(b);} sync();chips.append(row);}
   addRow(groups.keys,groups.labels,selection,k=>small?(id==='figure-1'?'#29363d':id==='figure-4a'?'#2b7b44':'#793ba3'):(groups.kind==='category'?'#637784':colors[k]||m().traces.find(t=>(t.legendgroup??t.name)===k)?.line?.color||m().traces.find(t=>(t.legendgroup??t.name)===k)?.marker?.color||'#708795'),groups.kind==='factor'?'Factors':groups.kind==='trace'?'Series':'Industries');
   if(['category','factor'].includes(groups.kind)&&traceSelection.size>1){const labels=Object.fromEntries([...traceSelection].map(k=>[k,k]));addRow([...traceSelection],labels,traceSelection,k=>seriesColor(k,m().traces.find(t=>t.name===k)?.marker?.color),id==='figure-5'?'Models':'Periods','secondary-chips');}
 }
 function filterTraces(metricObj){let ts=JSON.parse(JSON.stringify(metricObj.traces));if(groups.kind==='industry'){ts=ts.filter(t=>selection.has(t.meta));for(const t of ts){const old=t.line?.color; if(t.line){t.line.color=colors[t.meta];if(dual)t.line.dash=dashes[t.meta];}if(t.marker)t.marker.color=colors[t.meta];if(t.fillcolor&&old&&t.fillcolor.startsWith('rgba')){let hex=colors[t.meta];let rgb=[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16));t.fillcolor=`rgba(${rgb.join(',')},0.14)`;}}}else if(groups.kind==='category'||groups.kind==='factor'){ts=ts.filter(t=>traceSelection.has(t.name));for(const t of ts){const wanted=groups.kind==='category'?new Set([...selection].map(k=>names[k])):selection;const idx=t.x.map((v,i)=>wanted.has(v)?i:-1).filter(i=>i>=0);for(const k of ['x','y','customdata','text'])if(Array.isArray(t[k]))t[k]=idx.map(i=>t[k][i]);if(Array.isArray(t.marker?.color))t.marker.color=idx.map(i=>t.marker.color[i]);for(const k of ['array','arrayminus'])if(Array.isArray(t.error_y?.[k]))t.error_y[k]=idx.map(i=>t.error_y[k][i]);}}else ts=ts.filter(t=>selection.has(t.legendgroup??t.name));return ts;}
 function draw(){
  const mm=m(),wide=host.clientWidth>=560, font={family:'Palatino Linotype, Book Antiqua, Georgia, serif',size:wide?12:11,color:'#243c49'}, axis={automargin:true,gridcolor:'#dce3e7',gridwidth:.7,zerolinecolor:'#9caeb6',zerolinewidth:.8,showline:true,linecolor:'#9aabb3',linewidth:.8,ticks:'outside',ticklen:3,tickfont:{size:wide?11:10},fixedrange:false};
  let ts=filterTraces(mm);
  const layout={autosize:true,height:wide?360:350,paper_bgcolor:'#fff',plot_bgcolor:'#fff',margin:{l:wide?64:48,r:wide?20:12,t:35,b:45},font,xaxis:{...axis,title:{text:mm.xlabel,standoff:6}},yaxis:{...axis,title:{text:mm.ylabel,standoff:6}},showlegend:false,barmode:'group',bargap:.22,bargroupgap:.1,hovermode:'closest',dragmode:'zoom',hoverlabel:{font:{family:font.family,size:12},bgcolor:'#fff',bordercolor:'#9db0b9',align:'left'},annotations:[],shapes:[]};
  function title(text,x,y,xanchor='left',size=12){return {xref:'paper',yref:'paper',x,y,text,showarrow:false,xanchor,yanchor:'bottom',font:{size,color:'#243c49'},align:'left'};}
  function regions(xref,yref,from,showMarch=false){const out=[],stages=[['2010-01-01','2015-01-01','rgba(102,120,130,.075)'],['2015-01-01','2020-01-01','rgba(35,105,160,.075)'],['2020-01-01','2024-12-31','rgba(189,55,55,.055)']];for(const [a,b,c] of stages){if(b<=from)continue;out.push({type:'rect',xref,yref,x0:a<from?from:a,x1:b,y0:0,y1:1,line:{width:0},fillcolor:c,layer:'below'});}for(const [date,color,dash] of [['2015-01-01','#637784','dot'],['2020-01-01','#b94c44','dash'],...(showMarch?[['2022-03-01','#c78c43','dot']]:[])]){if(date<=from)continue;out.push({type:'line',xref,yref,x0:date,x1:date,y0:0,y1:1,line:{color,width:1,dash},layer:'above'});}return out;}
  function fmtLine(t){if(t.line){t.line.width=t.line.width===0?0:1.8;t.line.shape='linear';}if(t.mode==='markers'&&t.marker){t.marker.size=5;t.marker.opacity=.7;}}
  if(small){
   const active=[...Object.keys(names)].filter(k=>selection.has(k)),n=active.length,cols=wide&&n>1?2:1,rows=Math.ceil(n/cols), gapX=cols===2?.105:0,gapY=rows>1?(wide?.075:.06):0,pw=(1-gapX*(cols-1))/cols,ph=(1-gapY*(rows-1))/rows;
   const market=id==='figure-1'||mm.title==='Mkt-RF loading',from=market?'2010-01-01':'2015-01-01',c=id==='figure-4b'?'#753ba0':market?'#27343b':'#2a7b40';
   const original=ts;ts=[];layout.height=rows*(wide?175:195)+52;layout.margin={l:wide?43:43,r:16,t:36,b:32};delete layout.xaxis;delete layout.yaxis;layout.annotations=[];layout.shapes=[];layout.hovermode='closest';
   active.forEach((key,i)=>{const r=Math.floor(i/cols),col=i%cols,j=i+1,suffix=j===1?'':String(j),ax='x'+suffix,ay='y'+suffix,dx=[col*(pw+gapX),col*(pw+gapX)+pw],top=1-r*(ph+gapY),dy=[top-ph,top];
    layout['xaxis'+suffix]={...axis,domain:dx,anchor:ay,type:'date',range:[from,'2024-12-31'],tickmode:'array',tickvals:market?['2010-01-01','2015-01-01','2020-01-01','2024-01-01']:['2015-01-01','2018-01-01','2020-01-01','2024-01-01'],tickformat:'%Y',showticklabels:r===rows-1,automargin:false};
    layout['yaxis'+suffix]={...axis,domain:dy,anchor:ax,nticks:4,tickformat:'.2f',automargin:false,zeroline:id!=='figure-4b'};
    layout.annotations.push(title(names[key],dx[0],top+.012,'left',wide?12:11));layout.shapes.push(...regions(ax,ay+' domain',from,id!=='figure-1'));
    const local=original.filter(t=>t.meta===key);local.forEach(t=>{t.xaxis=ax;t.yaxis=ay;fmtLine(t);if(t.line){if(t.name.includes(' static ')||t.name.toLowerCase().includes('benchmark')||t.name.toLowerCase().includes('reference')){const match=t.name.match(/(2010–2014|2015–2019|2020–2024)/);t.line.color=market&&match?stageColors[match[0]]:'#4b5e69';t.line.dash='dash';t.line.width=1.2;}else{t.line.color=c;t.line.width=t.line.width===0?0:1.75;}}
     if(t.fillcolor)t.fillcolor=market?'rgba(100,122,135,.20)':'rgba(46,125,64,.17)';if(t.marker)t.marker.color=c;if(t.name.includes(' lower')||t.name.includes('95% band'))t.hoverinfo='skip';else t.hovertemplate='%{x|%b %Y}<br>'+mm.ylabel+': %{y:.4f}<extra>'+t.name+'</extra>';ts.push(t);});
   });
  }else if(dual){
   ts.forEach(t=>{fmtLine(t);t.line.color=colors[t.meta];t.line.dash='solid';t.xaxis='x';t.yaxis='y';t.hovertemplate='%{x|%b %Y}<br>Relative wealth: %{y:.3f}<extra>%{fullData.name}</extra>'});const second=filterTraces(spec.metrics[1]);second.forEach(t=>{fmtLine(t);t.line.color=colors[t.meta];t.line.dash='solid';t.xaxis='x2';t.yaxis='y2';t.hovertemplate='%{x|%b %Y}<br>Annualized volatility: %{y:.2f}%<extra>%{fullData.name}</extra>'});ts.push(...second);
   layout.height=wide?465:450;layout.margin={l:wide?62:48,r:16,t:35,b:37};const xa={...axis,type:'date',domain:[0,1],range:['2010-01-01','2024-12-31'],tickmode:'array',tickvals:['2010-01-01','2015-01-01','2020-01-01','2024-01-01'],tickformat:'%Y'};layout.xaxis={...xa,anchor:'y',showticklabels:false};layout.yaxis={...axis,domain:[.58,1],title:{text:'Relative wealth',standoff:6},rangemode:'tozero',nticks:5};layout.xaxis2={...xa,anchor:'y2',matches:'x'};layout.yaxis2={...axis,domain:[0,.43],title:{text:'Volatility (%)',standoff:5},rangemode:'tozero',nticks:5};layout.shapes=[...regions('x','y domain','2010-01-01'),...regions('x2','y2 domain','2010-01-01')];layout.annotations=[title('<b>A.</b> Relative industry wealth',0,1.025),title('<b>B.</b> Trailing 12-month annualized volatility',0,.46)];
  }else if(ts.length&&ts.every(t=>t.type==='bar')){
   // Horizontal group bars reproduce the original research figures' reading order.
   const metricName=mm.title,catFactor=groups.kind==='factor';let categoryOrder=[];
   for(const t of ts){const originalX=t.x.slice(),originalY=t.y.slice();t.x=originalY;t.y=originalX.map(v=>shortIndustry[v]||v);categoryOrder=t.y.slice();t.orientation='h';t.marker=t.marker||{};if(!Array.isArray(t.marker.color))t.marker.color=seriesColor(t.name,t.marker.color);t.marker.line={width:0};if(t.error_y){t.error_x={...t.error_y,color:'#637784',thickness:1,width:3};delete t.error_y;}if(t.customdata&&id==='figure-6'){t.marker.color=t.customdata.map((v,i)=>t.x[i]>=0?(v[0]<=.05?'#b73736':'#d49280'):'#699dbb');t.marker.line={color:t.customdata.map(v=>v[0]<=.05?'#79272b':'rgba(0,0,0,0)'),width:t.customdata.map(v=>v[0]<=.05?1.4:0)};t.hovertemplate='%{y}<br>Change: %{x:.4f}<br>Holm p (30 tests): %{customdata[0]:.4g}<br>Pointwise CI: [%{customdata[1]:.4f}, %{customdata[2]:.4f}]<extra></extra>';}else if(id==='figure-s2'&&t.customdata){t.hovertemplate='%{y}<br>−log₁₀(p): %{x:.4f}<br>Holm p: %{customdata:.4g}<extra></extra>';}else t.hovertemplate='%{y}<br>'+metricName+': %{x:.4f}<extra>%{fullData.name}</extra>';}
   let maxBars=ts.length,catN=categoryOrder.length;layout.height=Math.max(230,Math.min(465,catN*(maxBars>=6?49:maxBars>2?43:34)+85));layout.margin={l:wide?70:60,r:22,t:30,b:46};layout.xaxis={...axis,title:{text:mm.ylabel,standoff:7},nticks:6,zeroline:true};layout.yaxis={...axis,type:'category',categoryorder:'array',categoryarray:categoryOrder,autorange:'reversed',showgrid:false,tickfont:{size:12}};layout.annotations=[title(metricName,0,1.025)];if(mm.threshold!==undefined)layout.shapes=[{type:'line',xref:'x',x0:mm.threshold,x1:mm.threshold,yref:'paper',y0:0,y1:1,line:{color:'#a36a43',width:1.2,dash:'dash'}}];
   if(id==='figure-s2'){for(const t of ts){if(t.customdata){t.hovertemplate='%{y}<br>−log₁₀(Holm p): %{x:.4f}<extra></extra>';}}}
   if(id==='figure-6'){
     const shift=mm.title!=='Variance inflation factors';
     layout.paper_bgcolor='#fff';layout.plot_bgcolor='#fff';layout.height=wide?(shift?345:350):350;
     layout.margin={l:wide?70:57,r:wide?32:16,t:44,b:48};layout.bargap=.32;
     layout.xaxis.gridcolor='#e0e5e9';layout.xaxis.zerolinecolor='#596d78';layout.xaxis.zerolinewidth=1.3;
     if(shift){
       // Use the full factor-specific intervals, not just the bar lengths, to set the scale.
       const extent=Math.max(.1,...ts.flatMap(t=>t.customdata.flatMap(v=>[Math.abs(v[1]),Math.abs(v[2])])));
       layout.xaxis.range=[-extent*1.16,extent*1.16];
       layout.annotations=[title('<b>A.</b> '+mm.title+' — Stage 3 minus Stage 2',0,1.025)];
       for(const t of ts){t.error_x.color='#52646d';t.error_x.thickness=1.2;t.error_x.width=4;}
     }else{
       layout.xaxis.rangemode='tozero';layout.xaxis.range=[0,Math.max(1,...ts.flatMap(t=>t.x))*1.16];
       layout.annotations=[title('<b>B.</b> Factor multicollinearity across three stages',0,1.025)];
       layout.shapes=[{type:'line',xref:'x',x0:1,x1:1,yref:'paper',y0:0,y1:1,line:{color:'#697982',width:1,dash:'dot'}}];
       const palette={'2010–2014':'#6e7881','2015–2019':'#1d385b','2020–2024':'#b73736'};
       for(const t of ts){t.marker.color=palette[t.name]||t.marker.color;}
     }
   }
  }else{
   ts.forEach(fmtLine);layout.annotations=[title(mm.title,0,1.025)];
   if(mm.timeline){layout.xaxis.type='date';layout.shapes=regions('x','paper','2015-01-01',true);}
   if(mm.threshold!==undefined)layout.shapes=[{type:'line',xref:'paper',x0:0,x1:1,yref:'y',y0:mm.threshold,y1:mm.threshold,line:{color:'#b34536',width:1.2,dash:'dash'}}];
  }
  const config={responsive:true,displaylogo:false,displayModeBar:'hover',modeBarButtonsToRemove:['lasso2d','select2d','autoScale2d'],toImageButtonOptions:{format:'png',filename:id+'-interactive',scale:2}};
  busy=busy.catch(()=>{}).then(()=>Plotly.react(graph,ts,layout,config)).then(()=>{original.hidden=true;host.classList.add('chart-ready');}).catch(err=>{console.error(err);original.hidden=false;host.hidden=true;});return busy;
 }
 select.addEventListener('change',()=>{metric=Number(select.value);buildChips();draw()});reset.addEventListener('click',()=>{selection.clear();groups.keys.forEach(k=>selection.add(k));const all=m().traces.filter(t=>t.showlegend!==false).map(t=>t.name);traceSelection.clear();all.forEach(k=>traceSelection.add(k));chips.querySelectorAll('.series-chip').forEach(b=>{b.classList.remove('inactive');b.setAttribute('aria-pressed','true')});draw();});
 if(small||dual){const key=el('div','regime-key');for(const [label,color] of (id==='figure-1'||dual?[['2010–2014','#e6eaed'],['2015–2019','#e1edf6'],['2020–2024','#f8e9e8']]:[['2015–2019','#e1edf6'],['2020–2024','#f8e9e8']])){let item=el('span','regime-key-item');let sw=el('span','regime-swatch');sw.style.background=color;item.append(sw,document.createTextNode(label));key.append(item);}if(id==='figure-4a'||id==='figure-4b'){key.append(el('span','regime-event','Dotted orange: Mar 2022'));}host.insertBefore(key,graph);}
 buildChips();draw();
 let prevWide=host.clientWidth>=560; if('ResizeObserver' in window){new ResizeObserver(()=>{const nextWide=host.clientWidth>=560;if(nextWide!==prevWide){prevWide=nextWide;draw();}}).observe(host);}
}
const hosts=[...document.querySelectorAll('.inline-chart')];
// Draw as figures approach the viewport, keeping original figure as a fallback.
if('IntersectionObserver' in window){const ob=new IntersectionObserver(entries=>{for(const e of entries)if(e.isIntersecting){ob.unobserve(e.target);init(e.target.querySelector('.inline-chart'))}},{rootMargin:'1000px 0px'});hosts.forEach(h=>ob.observe(h.closest('figure')));}else hosts.forEach(init);
})();
