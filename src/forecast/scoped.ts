/**
 * 带道路范围请求的稀疏输运执行。
 *
 * 只计算依赖锥（grid/cone.ts）证明能影响交付目标的内部格与时段：
 *   - 锥外的初始量/入流仍按来源格读入，绝不把未交付的中间范围当成断开的内部边界；
 *   - 按相态各自的位移建立掩码稀疏路由，出界量按相态逐时段、整圈边界记账；
 *   - 每个交付的格-相态给出 confirmed-zero / present 状态，未交付者标记 uncomputed，
 *     全部流出域外的格单独登记；
 *   - 伴随只对真正交付的量（站点权重、道路沉积、边界出流、末态）回传，
 *     预算按真实稀疏工作区计算，检查点只驻留锥内活动格的状态。
 */
import { need, total, type Rect } from '../grid/mesh.js';
import { PHASES, names, phaseRouting,
  type PhaseRoute, type PhaseMotion } from '../grid/transport.js';
import { buildCone, type Cone, type ScopeRequest } from '../grid/cone.js';
import { Conversion } from '../physics/phase.js';
import { Settling } from '../physics/loss.js';
import type { Scenario } from './input.js';
import { Observer } from '../sensors/footprint.js';

export type CellStatus='uncomputed'|'confirmed-zero'|'present';
export const STATUS_UNCOMPUTED=0;
export const STATUS_ZERO=1;
export const STATUS_PRESENT=2;

export interface BoundaryLedger {
  step:number;
  /** 整圈边界各相态出界量，顺序 rain/wetSnow/ice。 */
  phaseEscape:number[];
  total:number;
}

export interface ScopedStep {
  step:number;
  active:boolean;
  /** 本时段道路交付窗内每个格-相态的状态（全网格长度，窗外为 uncomputed）。 */
  depositStatus:Uint8Array;
  airborneStatus:Uint8Array;
  boundary:BoundaryLedger;
  /** 本时段全部流出域外、域内不留任何质量的来源格。 */
  fullyExited:number[];
  sourceCells:number;
  landCells:number;
  routeEdges:number;
  routeBytes:number;
}

export interface ScopedAdjointSeed {
  /** 站点目标权重（训练用），长度等于站点数。 */
  observations?:Float64Array;
  /** 道路沉积的逐分量上游权重（只在交付窗内有效）。 */
  deposited?:Float64Array;
  /** 每步各相态的边界出流权重。 */
  boundary?:Float64Array[];
  /** 末态留空量权重。 */
  ending?:Float64Array;
}

export interface ScopedGradients {
  initial:Float64Array;
  injection:Float64Array[];
  fallout:Float64Array[];
  surface:Float64Array[];
  aloft:Float64Array[];
  humidity:Float64Array[];
}

export interface ScopedBudget {
  limit:number;
  peak:number;
  resident:number;
  workArrays:number;
  routeBytes:number;
  checkpointBytes:number;
  outputBytes:number;
  activeCellMax:number;
  strategy:'rolling'|'checkpoint';
  interval:number;
}

export interface ScopedResult {
  status:'complete';
  cone:Cone;
  steps:ScopedStep[];
  /** 道路窗内逐格-相态沉积量（窗外为 0，状态看 depositStatus）。 */
  deposited:Float64Array;
  airborne:Float64Array;
  boundary:BoundaryLedger[];
  boundaryTotal:number[];
  readings:{key:string;prediction:number|null;state:string}[];
  budget:ScopedBudget;
  gradients?:ScopedGradients;
  undeliverable:string[];
  executions:number;
}

export interface ScopedFailure {
  status:'limited';
  undeliverable:string[];
  required:number;
  limit:number;
  alternative?:string;
}

export interface ScopedOptions {
  gradient:boolean;
  strategy:'auto'|'rolling'|'checkpoint';
}

const EPS=1e-12;

interface OverlapMesh {
  size:number;
  at:(n:number)=>Rect;
  overlap:(b:Rect)=>Iterable<{n:number}>;
}

function nonzeroMask(field:Float64Array, cells:number, phases:number):Uint8Array {
  const mask=new Uint8Array(cells);
  for(let i=0;i<cells;i++)
    for(let p=0;p<phases;p++) if(field[i*phases+p]!==0) {mask[i]=1;break;}
  return mask;
}

function toIndexList(mask:Uint8Array):number[] {
  const out:number[]=[];
  for(let i=0;i<mask.length;i++) if(mask[i]) out.push(i);
  return out;
}

function toComponents(cellList:number[]):number[] {
  const out:number[]=[];
  for(const n of cellList) for(let p=0;p<PHASES;p++) out.push(n*PHASES+p);
  return out;
}

/** 与建表同一几何口径地预估掩码路由边数，不实际分配权重表。 */
function estimateRoute(mesh:OverlapMesh, motion:PhaseMotion, active:Uint8Array) {
  let edges=0;
  for(let s=0;s<mesh.size;s++) {
    if(!active[s]) continue;
    for(let p=0;p<PHASES;p++) {
      const dx=motion.dx[p][s], dy=motion.dy[p][s];
      const box=mesh.at(s);
      const moved={x0:box.x0+dx,x1:box.x1+dx,y0:box.y0+dy,y1:box.y1+dy};
      for(const _ of mesh.overlap(moved)) {edges++;void _;}
    }
  }
  const cells=mesh.size;
  const bytes=PHASES*((cells+1)*4 + edges*12 + cells*8 + cells*8);
  return {edges,bytes};
}

/** 选出能装入预算的最大重算区间；forceCheckpoint 时不允许全保留。装不下返回 -1。 */
function fitInterval(steps:number, perCheckpoint:number, fixed:number,
  limit:number, forceCheckpoint:boolean):number {
  if(fixed+perCheckpoint>limit) return -1;
  if(!forceCheckpoint && fixed+Math.ceil(steps/steps)*perCheckpoint<=limit) return steps;
  for(let interval=steps-1; interval>=1; interval--) {
    const cp=Math.ceil(steps/interval)*perCheckpoint;
    if(fixed+cp<=limit) return interval;
  }
  return 1;
}

function listUndeliverable(cone:Cone, request:ScopeRequest):string[] {
  const items:string[]=[];
  for(let t=0;t<cone.idle.length;t++) if(cone.idle[t])
    items.push(`时段 ${t} 无可达交付路径（可缩减时段）`);
  for(const road of request.roads)
    items.push(`道路 ${road.key} 窗 [${road.start},${road.end}) 的沉积与留空量`);
  if(request.boundary) items.push('整圈边界各相态出界量');
  return items;
}

interface Trace {
  injected:Float64Array; moved:Float64Array; converted:Float64Array;
  nextDep:Float64Array; escape:Float64Array;
  landList:number[]; sourceList:number[];
}

/**
 * 规划并执行一次范围请求。预算不足时不静默截断，而是返回 limited 与无法交付清单，
 * 或在可行时改用检查点重算策略。
 */
export function scopedForecast(task:Scenario, request:ScopeRequest,
  seed:ScopedAdjointSeed={}, options:Partial<ScopedOptions>={}):ScopedResult|ScopedFailure {
  const cells=task.mesh.size;
  const size=cells*PHASES;
  const steps=task.steps.length;
  const opt:ScopedOptions={gradient:options.gradient??false,strategy:options.strategy??'auto'};
  if(!opt.gradient && Object.keys(seed).length)
    need(false,'上游伴随需要启用反向执行（gradient:true）');
  if(seed.observations) need(seed.observations.length===task.stations.length,'站点伴随权重形状不符');
  if(seed.deposited) need(seed.deposited.length===size,'沉积伴随形状不符');
  if(seed.boundary) need(seed.boundary.length===steps &&
    seed.boundary.every(v=>v.length===PHASES),'边界伴随形状不符');
  if(seed.ending) need(seed.ending.length===size,'末态伴随形状不符');

  const injectionMask=task.steps.map(f=>nonzeroMask(f.injection,cells,PHASES));
  const initialMask=nonzeroMask(task.initial,cells,PHASES);
  const cone=buildCone(task.mesh,task.steps.map(f=>f.motion),request,injectionMask,initialMask);

  const estimates=task.steps.map((f,t)=>cone.idle[t]
    ?{edges:0,bytes:0}
    :estimateRoute(task.mesh,f.motion,cone.sources[t]));
  const routeBytes=estimates.reduce((a,e)=>a+e.bytes,0);
  const routeEdges=estimates.reduce((a,e)=>a+e.edges,0);
  const activeCellMax=Math.max(1,...cone.sourceCounts,...cone.landCounts);

  const fieldBytes=size*8;
  const workArrays=8*fieldBytes + 4*cells;
  const observerBytes=opt.gradient? task.stations.length*96 : task.stations.length*64;
  const outputBytes=cone.roadCells.reduce((a,v)=>a+v,0)*PHASES*2
    + steps*64 + task.stations.length*80;
  const fixed=routeBytes+workArrays+outputBytes+observerBytes+4096;
  const perCheckpoint=activeCellMax*PHASES*8;

  let interval=steps;
  let strategy:'rolling'|'checkpoint'='rolling';
  let checkpointBytes=0;
  if(opt.gradient) {
    if(opt.strategy==='rolling') {
      return {status:'limited',
        undeliverable:['回传梯度需要检查点；rolling 策略只做前向，不保留反传前件'],
        required:fixed,limit:task.options.memory,
        alternative:'改用 checkpoint/auto，或关闭 gradient 取前向交付'};
    }
    strategy='checkpoint';
    interval=fitInterval(steps,perCheckpoint,fixed,task.options.memory,
      opt.strategy==='checkpoint');
    if(interval<0) {
      return {status:'limited',undeliverable:listUndeliverable(cone,request),
        required:fixed+perCheckpoint,limit:task.options.memory,
        alternative:'缩小道路窗/时段，或改用 rolling 前向（不回传梯度）'};
    }
    checkpointBytes=Math.ceil(steps/interval)*perCheckpoint;
  }

  const peak=fixed+checkpointBytes;
  if(peak>task.options.memory) {
    return {status:'limited',undeliverable:listUndeliverable(cone,request),
      required:peak,limit:task.options.memory,
      alternative:opt.gradient?'rolling 前向（不回传梯度）或缩小道路窗/时段':undefined};
  }

  const budget:ScopedBudget={limit:task.options.memory,peak,resident:outputBytes+observerBytes,
    workArrays,routeBytes,checkpointBytes,outputBytes,activeCellMax,strategy,interval};

  return execute(task,request,seed,opt,cone,estimates,{...budget,routeEdges});
}

interface ExecPlan extends ScopedBudget { routeEdges:number }

/** 单步前向（锥内），返回伴随所需的中间量。 */
function forwardStep(task:Scenario, t:number, field:Float64Array, cone:Cone,
  route:PhaseRoute):{nextAir:Float64Array;nextDep:Float64Array;trace:Trace;escape:Float64Array} {
  const cells=task.mesh.size, size=cells*PHASES;
  const forcing=task.steps[t];
  const sourceList=toIndexList(cone.sources[t]);
  const landList=toIndexList(cone.land[t]);

  const injected=field.slice();
  for(const n of sourceList) for(let p=0;p<PHASES;p++)
    injected[n*PHASES+p]+=forcing.injection[n*PHASES+p];

  const image=route.project(injected);
  const moved=image.mass, escape=image.escape;

  const converted=new Float64Array(size);
  new Conversion(forcing.air,task.controls).forwardActive(moved,converted,landList);
  const nextAir=new Float64Array(size);
  const nextDep=new Float64Array(size);
  new Settling(forcing.fallout,forcing.air.duration)
    .forwardActive(converted,nextAir,nextDep,toComponents(landList));

  return {nextAir,nextDep,escape,
    trace:{injected,moved,converted,nextDep,escape,landList,sourceList}};
}

function execute(task:Scenario, request:ScopeRequest, seed:ScopedAdjointSeed,
  opt:ScopedOptions, cone:Cone,
  estimates:{edges:number;bytes:number}[], budget:ExecPlan):ScopedResult {
  const cells=task.mesh.size;
  const size=cells*PHASES;
  const steps=task.steps.length;

  const routes:(PhaseRoute|null)[]=task.steps.map((f,t)=>{
    if(cone.idle[t]) return null;
    const maxEdges=Math.max(0,Math.min(20_000_000,estimates[t].edges+PHASES));
    return phaseRouting(task.mesh,f.motion,maxEdges,cone.sources[t]);
  });

  const observer=new Observer(task.mesh,task.stations,steps,Math.floor(task.options.memory/24));
  const readings=new Float64Array(task.stations.length);
  const deposited=new Float64Array(size);
  const airborne=new Float64Array(size);
  const boundary:BoundaryLedger[]=[];
  const stepReports:ScopedStep[]=[];
  const traces:Trace[]=Array(steps);
  const checkpoints=new Map<number,{mask:Uint8Array;values:Float64Array}>();
  let executions=0;

  let field=new Float64Array(size);
  for(let n=0;n<cells;n++) if(cone.needInitial[n])
    for(let p=0;p<PHASES;p++) field[n*PHASES+p]=task.initial[n*PHASES+p];

  for(let t=0;t<steps;t++) {
    if(cone.idle[t]||!routes[t]) {
      boundary.push({step:t,phaseEscape:[0,0,0],total:0});
      stepReports.push(emptyStep(t,cone,estimates[t]));
      continue;
    }
    if(opt.gradient && t%Math.max(1,budget.interval)===0)
      checkpoints.set(t,{mask:cone.sources[t].slice(),values:compact(field,cone.sources[t])});

    const out=forwardStep(task,t,field,cone,routes[t]!);
    executions++;
    const {nextAir,nextDep,escape,trace}=out;
    traces[t]=trace;

    // 沉积只在交付窗内累计；留空量在所有落点格上保留最新状态，
    // 交付状态仍由 depositStatus/airborneStatus 区分窗外未计算。
    for(let n=0;n<cells;n++) if(cone.land[t][n])
      for(let p=0;p<PHASES;p++) airborne[n*PHASES+p]=nextAir[n*PHASES+p];
    for(let n=0;n<cells;n++) if(cone.delivery[t][n])
      for(let p=0;p<PHASES;p++) deposited[n*PHASES+p]+=nextDep[n*PHASES+p];
    observer.record(t,nextDep,readings);
    boundary.push({step:t,phaseEscape:[...escape],total:total(escape)});

    stepReports.push({step:t,active:true,
      ...markStatus(cone,t,nextDep,nextAir,routes[t]!,trace.sourceList,trace.landList),
      boundary:boundary[t],sourceCells:trace.sourceList.length,landCells:trace.landList.length,
      routeEdges:estimates[t].edges,routeBytes:estimates[t].bytes});
    field=nextAir;
  }

  const boundaryTotal=[0,1,2].map(p=>boundary.reduce((a,b)=>a+b.phaseEscape[p],0));
  const match=observer.compare(readings);
  // 对外只交付道路窗内的留空量；窗外格在结果里保持零并由状态标记为 uncomputed。
  const deliveredAirborne=new Float64Array(size);
  for(let t=0;t<steps;t++) for(let n=0;n<cells;n++) if(cone.delivery[t][n])
    for(let p=0;p<PHASES;p++) deliveredAirborne[n*PHASES+p]=airborne[n*PHASES+p];
  const result:ScopedResult={
    status:'complete',cone,steps:stepReports,deposited,airborne:deliveredAirborne,boundary,boundaryTotal,
    readings:match.readings.map(r=>({key:r.key,prediction:r.prediction,state:r.state})),
    budget,undeliverable:[],executions,
  };
  if(opt.gradient) {
    result.gradients=backward(task,cone,routes,traces,checkpoints,seed,observer,match,budget,
      ()=>{executions++;});
    result.executions=executions;
  }
  return result;
}

function compact(field:Float64Array, mask:Uint8Array):Float64Array {
  const out:number[]=[];
  for(let i=0;i<mask.length;i++) if(mask[i])
    for(let p=0;p<PHASES;p++) out.push(field[i*PHASES+p]);
  return Float64Array.from(out);
}

function emptyStep(t:number,cone:Cone, estimate:{edges:number;bytes:number}):ScopedStep {
  return {step:t,active:false,
    depositStatus:new Uint8Array(cone.sources[0].length*PHASES),
    airborneStatus:new Uint8Array(cone.sources[0].length*PHASES),
    boundary:{step:t,phaseEscape:[0,0,0],total:0},fullyExited:[],
    sourceCells:0,landCells:0,routeEdges:estimate.edges,routeBytes:estimate.bytes};
}

function markStatus(cone:Cone, t:number, dep:Float64Array, air:Float64Array,
  route:PhaseRoute, sourceList:number[], landList:number[]) {
  const cells=cone.sources[0].length;
  const depositStatus=new Uint8Array(cells*PHASES);
  const airborneStatus=new Uint8Array(cells*PHASES);
  for(let n=0;n<cells;n++) {
    if(!cone.delivery[t][n]) continue;
    for(let p=0;p<PHASES;p++) {
      const k=n*PHASES+p;
      depositStatus[k]=dep[k]>EPS?STATUS_PRESENT:STATUS_ZERO;
      airborneStatus[k]=air[k]>EPS?STATUS_PRESENT:STATUS_ZERO;
    }
  }
  const landed=new Uint8Array(cells);
  for(const n of landList) landed[n]=1;
  const fullyExited:number[]=[];
  for(const s of sourceList) {
    let anyInside=false;
    for(let p=0;p<PHASES;p++) if(route.routes[p].exterior[s]<1-EPS) anyInside=true;
    if(!anyInside && !landed[s]) fullyExited.push(s);
  }
  return {depositStatus,airborneStatus,fullyExited};
}

/**
 * 分段检查点伴随。每个区间从检查点重算前向轨迹，再逆序回传；
 * 伴随只在锥内活动格/分量上非零，与实际交付的量一一对应。
 */
function backward(task:Scenario, cone:Cone, routes:(PhaseRoute|null)[],
  forwardTraces:(Trace|undefined)[], checkpoints:Map<number,{mask:Uint8Array;values:Float64Array}>,
  seed:ScopedAdjointSeed, observer:Observer,
  match:ReturnType<Observer['compare']>, budget:ExecPlan,
  onRecompute:()=>void):ScopedGradients {
  const cells=task.mesh.size;
  const size=cells*PHASES;
  const steps=task.steps.length;

  const gInitial=new Float64Array(size);
  const gInjection=task.steps.map(()=>new Float64Array(size));
  const gFallout=task.steps.map(()=>new Float64Array(size));
  const gSurface=task.steps.map(()=>new Float64Array(cells));
  const gAloft=task.steps.map(()=>new Float64Array(cells));
  const gHumidity=task.steps.map(()=>new Float64Array(cells));

  // 末态伴随作用在最后一个活动步的留空场上；其后若有空闲步，状态在那些步不发生演化。
  const lastActive=cone.idle.map((v,i)=>v?-1:i).filter(i=>i>=0).at(-1);
  const endingSeed=seed.ending?seed.ending.slice():new Float64Array(size);
  let carry=new Float64Array(size);
  const depositSeed=seed.deposited?seed.deposited.slice():new Float64Array(size);
  const interval=Math.max(1,budget.interval);

  for(let end=steps; end>0; ) {
    // 找本区间起点：最后一个 <= end-1 的检查点。
    let start=0;
    for(let c=end-1;c>=0;c--) if(checkpoints.has(c)) {start=c;break;}
    // 全保留（单段覆盖全程）时直接复用前向轨迹，避免重算引入掩码错位；
    // 否则从检查点重算 [start,end) 的前向轨迹（锥内）。
    const reuseAll = start===0 && end===steps;
    const traces:Trace[]=Array(end-start);
    if(!reuseAll) {
      let field=new Float64Array(size);
      if(start===0) {
        for(let n=0;n<cells;n++) if(cone.needInitial[n])
          for(let p=0;p<PHASES;p++) field[n*PHASES+p]=task.initial[n*PHASES+p];
      } else {
        const cp=checkpoints.get(start)!;
        expand(cp.values,cp.mask,field);
      }
      for(let t=start;t<end;t++) {
        if(cone.idle[t]||!routes[t]) continue;
        const out=forwardStep(task,t,field,cone,routes[t]!);
        onRecompute();
        traces[t-start]=out.trace;
        field=out.nextAir;
      }
    }

    for(let t=end-1;t>=start;t--) {
      const trace=traces[t-start] ?? forwardTraces[t];
      if(cone.idle[t]||!routes[t]||!trace) continue;
      const forcing=task.steps[t];
      const {landList,sourceList}=trace;
      const componentList=toComponents(landList);

      // 站点观测只在训练显式给出目标权重时才进入伴随；纯范围请求不包含站点损失，
      // 不能把读数残差默认反传（那会凭空加入未交付的目标）。
      const obsAdjoint=seed.observations
        ?observer.pullback(t,match.readings,seed.observations)
        :new Float64Array(size);
      // 道路沉积只在本时段交付窗内的格才交付，沉积伴随只在这些格注入；
      // 站点观测有自己的足迹，不受道路窗掩码限制。
      const depAdjoint=new Float64Array(size);
      for(let i=0;i<size;i++) depAdjoint[i]=obsAdjoint[i];
      for(let n=0;n<cells;n++) if(cone.delivery[t][n])
        for(let p=0;p<PHASES;p++)
          depAdjoint[n*PHASES+p]+=depositSeed[n*PHASES+p];
      // 末态留空量的伴随在最后活动步注入状态伴随。
      if(t===lastActive) for(let i=0;i<size;i++) carry[i]+=endingSeed[i];

      const settledMass=new Float64Array(size);
      const settledIntensity=new Float64Array(size);
      new Settling(forcing.fallout,forcing.air.duration)
        .backwardActive(trace.converted,carry,depAdjoint,settledMass,settledIntensity,componentList);
      for(const k of componentList) gFallout[t][k]=settledIntensity[k];

      const convState=new Float64Array(size);
      const air={duration:0,surface:new Float64Array(cells),
        aloft:new Float64Array(cells),humidity:new Float64Array(cells)};
      new Conversion(forcing.air,task.controls)
        .backwardActive(trace.moved,settledMass,convState,air,landList);
      for(const n of landList) {
        gSurface[t][n]=air.surface[n];gAloft[t][n]=air.aloft[n];gHumidity[t][n]=air.humidity[n];
      }

      const escapeWeight=seed.boundary?.[t]??new Float64Array(PHASES);
      const pulled=routes[t]!.pullback(convState,escapeWeight);
      for(const n of sourceList) for(let p=0;p<PHASES;p++)
        gInjection[t][n*PHASES+p]=pulled[n*PHASES+p];

      // carry 已在沉积伴随中被消费；平流转置结果即上一步状态伴随。
      // 掩码路由在无路径的来源上自然给出零，不能再按本步 sourceList 二次清零，
      // 否则会丢掉经更早时段 land 格继续回传的伴随。
      carry=pulled;
    }
    end=start;
  }

  for(let n=0;n<cells;n++) if(cone.needInitial[n])
    for(let p=0;p<PHASES;p++) gInitial[n*PHASES+p]=carry[n*PHASES+p];

  return {initial:gInitial,injection:gInjection,fallout:gFallout,
    surface:gSurface,aloft:gAloft,humidity:gHumidity};
}

function expand(compact:Float64Array, mask:Uint8Array, target:Float64Array) {
  let cursor=0;
  for(let i=0;i<mask.length;i++) if(mask[i])
    for(let p=0;p<PHASES;p++) target[i*PHASES+p]=compact[cursor++];
}

export function scopeDocument(request:ScopeRequest) {
  return {boundary:request.boundary,
    roads:request.roads.map(r=>({key:r.key,start:r.start,end:r.end,
      region:[r.region.x0,r.region.y0,r.region.x1,r.region.y1]}))};
}

export function phaseNames() {return [...names];}
