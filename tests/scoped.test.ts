import assert from 'node:assert/strict';
import {test} from 'node:test';
import {Mesh,total} from '../src/grid/mesh.js';
import {phaseRouting,PhaseMotion,geometricPredecessors,
  geometricDestinations,CapacityError} from '../src/grid/transport.js';
import {buildCone,readScopeRequest} from '../src/grid/cone.js';
import {scopedForecast,STATUS_PRESENT,STATUS_ZERO,STATUS_UNCOMPUTED,
  type ScopedResult,type ScopedFailure} from '../src/forecast/scoped.js';
import {forecast} from '../src/forecast/run.js';
import {scenario} from '../src/forecast/input.js';
import {synthetic} from '../src/forecast/sample.js';
import {roadDemo} from '../src/forecast/roadDemo.js';
import {Conversion} from '../src/physics/phase.js';
import {Settling} from '../src/physics/loss.js';
import {close} from './support.js';

function masks(field:Float64Array,cells:number){
  const m=new Uint8Array(cells);
  for(let i=0;i<cells;i++)for(let p=0;p<3;p++)if(field[i*3+p]!==0){m[i]=1;break;}
  return m;
}

test('按相态位移各自走不同距离，几何路由不依赖当前水量',()=>{
  const m=new Mesh([0,1,4,6],[0,2,5]);
  const motion:PhaseMotion={
    dx:[Float64Array.of(.4,1.1,-2,1,7,-.8),Float64Array.of(.9,2,-1,.5,7,-.3),
        Float64Array.of(-.4,.2,3,1,7,1.2)],
    dy:[Float64Array.of(.9,1,-1,-.1,0,1.5),Float64Array.of(.4,.5,-1,.8,0,.9),
        Float64Array.of(-.9,1.5,.2,-.6,0,.4)]};
  const route=phaseRouting(m,motion,200);
  // 三个相态的目标格可以不同。
  const e0=route.entries(0,0), e2=route.entries(2,0);
  assert.notDeepEqual(e0.inside.map(x=>x.to),e2.inside.map(x=>x.to));
  // 守恒：每个相态内部权重+出界=1。
  for(let p=0;p<3;p++){const e=route.entries(p,4);
    close(total(e.inside.map(x=>x.weight))+e.exterior,1);}
  // 即使输入某相态全为零，该相态路由仍按几何完整建立（不被跳过）。
  const mass=new Float64Array(m.size*3); // 全零
  for(let i=0;i<m.size;i++)mass[i*3]=1+i; // 只有雨非零
  const out=route.project(mass);
  close(total(out.mass)+total(out.escape),total(mass));
  // 转置恒等式。
  const g=Float64Array.from({length:m.size*3},(_,i)=>.7-i/11);
  const esc=Float64Array.of(.2,-.4,.6);
  const pull=route.pullback(g,esc);
  const lhs=total(out.mass.map((v,i)=>v*g[i]))+total(out.escape.map((v,i)=>v*esc[i]));
  close(lhs,total(pull.map((v,i)=>v*mass[i])));
});

test('几何回溯与正向落点互为转置，且只看位移不看水量',()=>{
  const m=new Mesh([0,1,4,6],[0,2,5]);
  const motion:PhaseMotion={dx:[new Float64Array(m.size).fill(1.5),
    new Float64Array(m.size).fill(.5),new Float64Array(m.size).fill(-2)],
    dy:[new Float64Array(m.size),new Float64Array(m.size),new Float64Array(m.size)]};
  const sources=new Uint8Array(m.size);sources[0]=sources[2]=1;
  const targets=geometricDestinations(m,motion,0,sources);
  const back=geometricPredecessors(m,motion,0,targets);
  // 每个真实来源都应被回溯找到（其它格也可能因共落格被纳入，属正常）。
  for(let s=0;s<m.size;s++)if(sources[s])assert.equal(back[s],1);
  // 反向：任一被回溯格的落点确实命中目标集合。
  for(let s=0;s<m.size;s++)if(back[s]){
    const dest=geometricDestinations(m,motion,0,
      Uint8Array.from({length:m.size},(_,i)=>i===s?1:0));
    assert.ok([...dest].some((v,i)=>v&&targets[i]));
  }
});

test('依赖锥只保留能到达道路窗的格，且满足来源⊆上一步落点',()=>{
  const t=scenario(synthetic(8,6,12));
  const cells=t.mesh.size;
  const inj=t.steps.map(f=>masks(f.injection,cells));
  const init=masks(t.initial,cells);
  const cone=buildCone(t.mesh,t.steps.map(f=>f.motion),
    {roads:[{key:'窄路',start:8,end:12,region:{x0:6,y0:4,x1:8,y1:6}}],boundary:false},inj,init);
  // 晚而窄的窗口下，越靠近交付时段，所需来源格越少，锥是真正稀疏的。
  assert.ok(Math.min(...cone.sourceCounts)<cells);
  assert.ok(cone.sourceCounts.at(-1)!<cone.sourceCounts[0]);
  for(let tt=1;tt<t.steps.length;tt++)
    for(let n=0;n<cells;n++)
      if(cone.sources[tt][n]) assert.ok(cone.land[tt-1][n]);
  // 道路窗外的格不进入交付掩码。
  let deliveredOutside=0;
  for(let tt=0;tt<t.steps.length;tt++)for(let n=0;n<cells;n++)
    if(cone.delivery[tt][n]&&!cone.roadCells[n])deliveredOutside++;
  assert.equal(deliveredOutside,0);
  // 边界交付会把锥扩到全域（整圈出界需要所有格）。
  const full=buildCone(t.mesh,t.steps.map(f=>f.motion),
    {roads:[{key:'窄路',start:3,end:6,region:{x0:4,y0:2,x1:6,y1:3.5}}],boundary:true},inj,init);
  assert.deepEqual(full.landCounts,new Array(t.steps.length).fill(cells));
});

test('范围请求的道路沉积与全域结果逐分量一致，窗外不交付',()=>{
  const t=scenario(synthetic(6,4,6));
  const box={x0:4,y0:2,x1:6,y1:3.5};
  const full=forecast({...t,options:{...t.options,gradient:false}});
  const r=scopedForecast(t,
    {roads:[{key:'N',start:2,end:4,region:box}],boundary:false},{},{gradient:false});
  assert.equal(r.status,'complete');
  const res=r as ScopedResult;
  const road=new Set([...t.mesh.overlap(box)].map(o=>o.n));
  // 用全域算子逐窗重算道路沉积作为基准。
  let field=t.initial;const expect=new Float64Array(t.initial.length);
  for(let tt=0;tt<6;tt++){
    const f=t.steps[tt];
    const injected=field.slice();for(let i=0;i<injected.length;i++)injected[i]+=f.injection[i];
    const moved=phaseRouting(t.mesh,f.motion,5e6).project(injected);
    const conv=new Conversion(f.air,t.controls).forward(moved.mass);
    const part=new Settling(f.fallout,f.air.duration).forward(conv);
    if(tt>=2&&tt<4)for(const n of road)for(let p=0;p<3;p++)expect[n*3+p]+=part.deposited[n*3+p];
    field=part.airborne;
  }
  for(let i=0;i<expect.length;i++)close(res.deposited[i],expect[i]);
  for(let n=0;n<t.mesh.size;n++)if(!road.has(n))
    for(let p=0;p<3;p++)assert.equal(res.deposited[n*3+p],0);
});

test('整圈边界各相态出界量与全域运行完全一致',()=>{
  const t=scenario(synthetic(6,4,6));
  const full=forecast({...t,options:{...t.options,gradient:false}});
  const r=scopedForecast(t,
    {roads:[{key:'A',start:0,end:6,region:{x0:0,y0:0,x1:2,y1:2}}],boundary:true},
    {},{gradient:false}) as ScopedResult;
  for(let p=0;p<3;p++)close(r.boundaryTotal[p],full.exterior[p]);
  let stepSum=0;for(const b of r.boundary)for(let p=0;p<3;p++)stepSum+=b.phaseEscape[p];
  close(stepSum,total(full.exterior));
});

test('三态可分辨：已证实为零、有值、未计算互不混淆',()=>{
  const t=scenario(synthetic(6,4,6));
  const box={x0:4,y0:2,x1:6,y1:3.5};
  const r=scopedForecast(t,{roads:[{key:'N',start:2,end:4,region:box}],boundary:false},
    {},{gradient:false}) as ScopedResult;
  const cells=t.mesh.size;
  for(const s of r.steps){
    for(let n=0;n<cells;n++){
      const inWindow=s.active && r.cone.delivery[s.step][n];
      for(let p=0;p<3;p++){
        const v=s.depositStatus[n*3+p];
        if(!inWindow)assert.equal(v,STATUS_UNCOMPUTED);
        else assert.ok(v===STATUS_ZERO||v===STATUS_PRESENT);
      }
    }
  }
  // 三态都应出现：交付窗内只有 zero/present，窗外一律 uncomputed。
  const used=new Set<number>();
  for(const s of r.steps)for(const v of s.depositStatus)used.add(v);
  assert.ok(used.has(STATUS_UNCOMPUTED));
  assert.ok(used.has(STATUS_PRESENT)||used.has(STATUS_ZERO));
});

test('范围伴随与自身目标的有限差分一致，锥外梯度严格为零',()=>{
  const t=scenario(synthetic(5,4,6));
  const cells=t.mesh.size,size=cells*3,steps=t.steps.length;
  const box={x0:2,y0:1,x1:4,y1:3};
  const pre=scopedForecast(t,{roads:[{key:'N',start:1,end:5,region:box}],boundary:true},
    {},{gradient:false}) as ScopedResult;
  const seed:{observations:Float64Array;boundary:Float64Array[];
    deposited:Float64Array;ending:Float64Array}={
    observations:Float64Array.from(t.stations,(_,i)=>i===0?1.2:0),
    boundary:Array.from({length:steps},()=>Float64Array.of(.3,.5,.7)),
    deposited:new Float64Array(size),ending:new Float64Array(size)};
  for(let n=0;n<cells;n++)if(pre.cone.roadCells[n])for(let p=0;p<3;p++){
    seed.deposited[n*3+p]=(p-1)*.1;seed.ending[n*3+p]=(p-2)*.13;}
  const run=scopedForecast(t,{roads:[{key:'N',start:1,end:5,region:box}],boundary:true},
    seed,{gradient:true}) as ScopedResult;
  assert.ok(run.gradients);
  const eps=1e-6;
  const objective=(q:ReturnType<typeof scenario>)=>{
    const r=scopedForecast(q,{roads:[{key:'N',start:1,end:5,region:box}],boundary:true},
      {},{gradient:false}) as ScopedResult;
    let o=1.2*(r.readings[0].prediction??0);
    for(let tt=0;tt<steps;tt++)for(let p=0;p<3;p++)o+=seed.boundary[tt][p]*r.boundary[tt].phaseEscape[p];
    for(let i=0;i<size;i++)o+=seed.deposited[i]*r.deposited[i]+seed.ending[i]*r.airborne[i];
    return o;};
  for(const idx of [0,6,size-3]){
    const plus={...t,initial:t.initial.slice()};plus.initial[idx]+=eps;
    const minus={...t,initial:t.initial.slice()};minus.initial[idx]-=eps;
    const fd=(objective(plus)-objective(minus))/(2*eps);
    assert.ok(Math.abs(fd-run.gradients!.initial[idx])<=1e-4*Math.max(1,Math.abs(fd)),
      `idx ${idx} fd ${fd} ad ${run.gradients!.initial[idx]}`);
  }
  // 锥外初始格与非来源入流的梯度必须严格为零。
  for(let n=0;n<cells;n++)if(!run.cone.needInitial[n])
    for(let p=0;p<3;p++)assert.equal(run.gradients!.initial[n*3+p],0);
  for(let tt=0;tt<steps;tt++)for(let n=0;n<cells;n++)if(!run.cone.sources[tt][n])
    for(let p=0;p<3;p++)assert.equal(run.gradients!.injection[tt][n*3+p],0);
});

test('预算不足时给出可容纳替代或明确无法交付清单，不静默截断',()=>{
  const t=scenario(synthetic(8,6,10));
  const tight={...t,options:{...t.options,memory:2048}};
  const r=scopedForecast(tight,
    {roads:[{key:'A',start:0,end:10,region:{x0:0,y0:0,x1:2,y1:2}}],boundary:true},
    {},{gradient:true});
  // 极小预算下要么 limited，要么 complete 且峰值不超限。
  if(r.status==='limited'){
    const f=r as ScopedFailure;
    assert.ok(f.undeliverable.length>0);
    assert.ok(f.required>f.limit);
  } else {
    assert.ok((r as ScopedResult).budget.peak<=tight.options.memory);
  }
  // rolling 不能用于回传梯度。
  const rolling=scopedForecast(t,
    {roads:[{key:'A',start:0,end:10,region:{x0:0,y0:0,x1:2,y1:2}}],boundary:false},
    {},{gradient:true,strategy:'rolling'}) as ScopedFailure;
  assert.equal(rolling.status,'limited');
  assert.ok(rolling.alternative);
  // 正常预算下完整可交付。
  const ok=scopedForecast(t,
    {roads:[{key:'A',start:0,end:10,region:{x0:0,y0:0,x1:2,y1:2}}],boundary:true},
    {},{gradient:false}) as ScopedResult;
  assert.equal(ok.status,'complete');
  assert.ok(ok.budget.peak<=t.options.memory);
});

test('两片不相交道路：翻转第二时段冻粒方向改变出界账与道路状态，锥几何不依赖水量',()=>{
  const base=roadDemo(12,3,5,false);
  const flip=roadDemo(12,3,5,true);
  const req=(d:typeof base)=>({roads:[
    {key:'道路A',start:0,end:5,region:d.roadA},{key:'道路B',start:2,end:5,region:d.roadB}],
    boundary:true});
  const rb=scopedForecast(base.scenario,req(base),{},{gradient:false}) as ScopedResult;
  const rf=scopedForecast(flip.scenario,req(flip),{},{gradient:false}) as ScopedResult;
  // 几何连通锥只由位移决定：两情景来源/落点集合相同。
  assert.deepEqual(rb.cone.sourceCounts,rf.cone.sourceCounts);
  // 但冻粒的出界时间分布发生变化（基准仅末期，翻转在第二时段即出界）。
  const iceAt=(r:ScopedResult,t:number)=>r.boundary[t].phaseEscape[2];
  assert.equal(iceAt(rb,1),0);
  assert.ok(iceAt(rf,1)>0);
  assert.notDeepEqual(rb.boundary.map(b=>b.phaseEscape[2]),
    rf.boundary.map(b=>b.phaseEscape[2]));
  // 道路 B 的冻粒交付状态不同：范围外转换来源在翻转后不可省略。
  const bCells=new Set([...base.scenario.mesh.overlap(base.roadB)].map(o=>o.n));
  const icePresent=(r:ScopedResult)=>r.steps.reduce((a,s)=>{
    let k=0;for(const n of bCells)if(s.depositStatus[n*3+2]===STATUS_PRESENT)k++;return a+k;},0);
  assert.notEqual(icePresent(rb),icePresent(rf));
  // 两情景各自的整圈边界账与全域运行逐相态一致（这是范围外也不漏算的关键）。
  for(const d of [base,flip]){
    const r=scopedForecast(d.scenario,req(d),{},{gradient:false}) as ScopedResult;
    const full=forecast(d.scenario);
    for(let p=0;p<3;p++)close(r.boundaryTotal[p],full.exterior[p]);
  }
});

test('范围请求解析校验道路窗与边界开关',()=>{
  const r=readScopeRequest({boundary:false,roads:[
    {key:'A',start:0,end:2,region:[0,0,1,1]}]},4);
  assert.equal(r.boundary,false);
  assert.equal(r.roads[0].key,'A');
  assert.throws(()=>readScopeRequest({roads:[
    {key:'A',start:2,end:2,region:[0,0,1,1]}]},4),/终点/);
  assert.throws(()=>readScopeRequest({roads:[]},4),/道路/);
});

test('掩码路由在预算超限时抛出容量错误而非截断',()=>{
  const m=new Mesh([0,1,4,6],[0,2,5]);
  const motion:PhaseMotion={dx:[new Float64Array(m.size).fill(.9),
    new Float64Array(m.size).fill(.5),new Float64Array(m.size).fill(-.4)],
    dy:[new Float64Array(m.size),new Float64Array(m.size),new Float64Array(m.size)]};
  assert.throws(()=>phaseRouting(m,motion,0),CapacityError);
});
