/** 以本地资料调用算子并复查原始规程。 */
import {resolve} from 'node:path';
import { pathToFileURL } from 'node:url';
import { Mesh, need, list, object, number, total, vector, rect, integer } from './grid/mesh.js';
import { phaseRouting, names } from './grid/transport.js';
import { split,remesh } from './grid/remesh.js';
import { layer,mergeLayers } from './grid/mosaic.js';
import { controls,scenario } from './forecast/input.js';
import { forecast } from './forecast/run.js';
import { transposeIdentity } from './forecast/identity.js';
import { batch,batchRules,tasks } from './forecast/batch.js';
import { heldOut } from './sensors/holdout.js';
import { attributable,readAttribution } from './sensors/localization.js';
import { tangent,readDirection } from './physics/tangent.js';
import { accumulate,windows } from './forecast/accumulation.js';
import { compare,region } from './forecast/quality.js';
import { direction,position,readSeed } from './forecast/sensitivity.js';
import { synthetic } from './forecast/sample.js';
import { risk } from './forecast/hazard.js';
import { scopedForecast, STATUS_PRESENT, STATUS_ZERO, STATUS_UNCOMPUTED,
  type ScopedResult, type ScopedFailure } from './forecast/scoped.js';
import { readScopeRequest } from './grid/cone.js';
import { roadDemo } from './forecast/roadDemo.js';
import { ensemble,members,paired } from './sensors/uncertainty.js';
import { byRegion,byValue,readBands,readGroups } from './sensors/verify.js';
import { readRules } from './fit/calibrate.js';
import { continueFit,persistFit,resumeFrom } from './storage/training.js';
import { canonical,parseFile,writeFile } from './storage/files.js';
import { brief,output,reproduce,saveRun } from './storage/runs.js';

const operators={
  async batch(args:string[]) {
    count(args,2);
    const o=object(await parseFile(args[0]),['tasks'],['options']);
    const result=batch(tasks(o.tasks),batchRules(o.options??{}));
    const items=result.entries.map(entry=>({
      key:entry.key,result:entry.result,details:entry.full?output(entry.full):null,
    }));
    await writeFile(args[1],{...result,entries:items});
    return {file:args[1],strategy:result.order,summary:items.map(x=>({key:x.key,...x.result})),
      maximum:result.maximum,resident:result.retained};
  },
  async route(args:string[]) {
    count(args,3);
    const task=scenario(await parseFile(args[0]));
    const index=integer(Number(args[1]),'时间步',0,task.steps.length-1);
    const origin=integer(Number(args[2]),'来源格',0,task.mesh.size-1);
    const motion=task.steps[index].motion;
    const map=phaseRouting(task.mesh,motion,
      Math.min(20_000_000,Math.floor(task.options.memory/12)));
    const edges=names.map((name,phase)=>({phase:name,...map.entries(phase,origin)}));
    return {index,origin,edges,
      escape:edges.map(e=>e.exterior),weight:edges.map(e=>total(e.inside.map(x=>x.weight)))};
  },
  async source(args:string[]) {
    count(args,2);
    const project=scenario(await parseFile(args[0]));
    return attributable(project,readAttribution(await parseFile(args[1]),project));
  },
  async adjoint(args:string[]) {
    count(args,2);
    const project=scenario(await parseFile(args[0]));
    const doc=object(await parseFile(args[1]),['direction'],['seed']);
    return transposeIdentity(project,readDirection(doc.direction,project),readSeed(doc.seed??{},project));
  },
  async tangent(args:string[]) {
    count(args,2);
    const project=scenario(await parseFile(args[0]));
    const values=tangent(project,readDirection(await parseFile(args[1]),project));
    return {...values,ending:[...values.ending],deposited:[...values.deposited],exterior:[...values.exterior]};
  },
  async holdout(args:string[]) {
    count(args,2);
    const project=scenario(await parseFile(args[0]));
    const doc=object(await parseFile(args[1]),[],['spatial','temporal','maxGroups','fit']);
    return heldOut(project,readRules(doc.fit??{}),{
      spatial:number(doc.spatial??.65,'空间重叠'),temporal:number(doc.temporal??.65,'时间重叠'),
      maxGroups:integer(doc.maxGroups??20,'折数',2,50),
    });
  },
  async sample(args:string[]) {
    count(args,1);
    const data=synthetic();
    await writeFile(args[0],data);
    return {file:args[0],kind:'合成雨雪',steps:data.steps.length,stations:data.stations.length};
  },
  async run(args:string[]) {
    count(args,2,3);
    const task=scenario(await parseFile(args[0]));
    const upstream=args[2]?readSeed(await parseFile(args[2]),task):{};
    const result=forecast(task,upstream);
    const digest=await saveRun(args[1],task,result,upstream);
    return {...brief(result),digest,file:args[1]};
  },
  async replay(args:string[]) {
    count(args,1);
    return reproduce(args[0]);
  },
  async compare(args:string[]) {
    count(args,2);
    return compare(scenario(await parseFile(args[0])),controls(await parseFile(args[1])));
  },
  async derivative(args:string[]) {
    count(args,2);
    const task=scenario(await parseFile(args[0]));
    const request=object(await parseFile(args[1]),['position','epsilon'],['seed']);
    return direction(task,position(request.position,task),number(request.epsilon,'扰动'),
      readSeed(request.seed??{},task));
  },
  async fit(args:string[]) {
    count(args,2,4);
    const t=scenario(await parseFile(args[0]));
    const rules=readRules(args[2]?await parseFile(args[2]):{});
    const previous=args[3]?await resumeFrom(args[3],t,rules):undefined;
    const history=continueFit(t,rules,previous);
    await persistFit(args[1],history);
    return {output:args[1],input:history.input,head:history.head,stages:history.stages.length,
      latest:history.stages.at(-1)};
  },
  async windows(args:string[]) {
    count(args,2);
    const t=scenario(await parseFile(args[0]));
    return accumulate(t,windows(await parseFile(args[1]),t.steps.length));
  },
  async regions(args:string[]) {
    count(args,2);
    const task=scenario(await parseFile(args[0]));
    const request=object(await parseFile(args[1]),['region'],['split','iceDensity','coverage','minimumArea','minimumSupport']);
    const run=forecast({...task,options:{...task.options,gradient:false}});
    const divided=split(task.mesh,number(request.split??1,'细分倍数',1,12));
    const mapped=remesh(task.mesh,divided,run.deposited);
    const coverage=request.coverage===undefined?mapped.supported:vector(request.coverage,'风险覆盖',divided.size,0,1);
    const rules={iceDensity:number(request.iceDensity??.1,'风险阈值'),
      minimumArea:number(request.minimumArea??0,'最小面积'),
      minimumSupport:number(request.minimumSupport??.8,'最小支持')};
    return {footprint:region(divided,mapped.masses,rect(request.region)),source:total(run.deposited),
      destination:mapped.destinationTotal,risks:risk(divided,mapped.masses,coverage,rules)};
  },
  async ensemble(args:string[]) {
    count(args,2);
    const task=scenario(await parseFile(args[0]));
    const d=object(await parseFile(args[1]),['threshold','members'],['compare']);
    const incoming=members(d.members),level=number(d.threshold,'阈值',0,1e12);
    return d.compare===undefined?ensemble(task,incoming,level):
      {changes:paired(task,incoming,members(d.compare),level)};
  },
  async assess(args:string[]) {
    count(args,2);
    const task=scenario(await parseFile(args[0]));
    const d=object(await parseFile(args[1]),['regions','bands']);
    const matched=forecast({...task,options:{...task.options,gradient:false}}).match;
    return {regions:byRegion(matched,task.stations,readGroups(d.regions)),bands:byValue(matched,readBands(d.bands))};
  },
  async mosaic(args:string[]) {
    count(args,2);
    const q=object(await parseFile(args[0]),['grid','layers'],['maxEdges']);
    const axes=object(q.grid,['x','y']);
    const mesh=new Mesh(axes.x,axes.y);
    const found=mergeLayers(mesh,list(q.layers,'不同观测来源',1,30,layer),
      number(q.maxEdges??2_000_000,'重叠数预算'));
    const output={grid:mesh.document(),mass:[...found.mass],coverage:[...found.coverage],
      contributors:found.contributors,omitted:found.omitted};
    await writeFile(args[1],output);
    return {file:args[1],areaCells:mesh.size,total:total(found.mass)};
  },
  async scope(args:string[]) {
    count(args,2,3);
    const task=scenario(await parseFile(args[0]));
    const raw=await parseFile(args[1]);
    const requestDoc=object(raw,['roads'],['boundary','gradient','seed','strategy']);
    const request=readScopeRequest(requestDoc,task.steps.length);
    const gradient=requestDoc.gradient===true;
    const strategy=(requestDoc.strategy??'auto') as 'auto'|'rolling'|'checkpoint';
    need(strategy==='auto'||strategy==='rolling'||strategy==='checkpoint','执行方式无效');
    const seed=parseScopedSeed(requestDoc.seed??{},task);
    const result=scopedForecast(task,request,seed,{gradient,strategy});
    if(result.status==='limited') return summarizeFailure(result);
    const out=args[2]??args[1]+'.scoped.json';
    await writeFile(out,presentScoped(result,request));
    return {file:out,...summarizeScoped(result)};
  },
  async roaddemo(args:string[]) {
    count(args,0,1);
    const flip=args[0]==='flip';
    need(args.length===0||flip,'参数只能是 flip（冻粒折回）或留空（基准）');
    const demo=roadDemo(12,3,5,flip);
    const request={roads:[
      {key:'道路A',start:0,end:5,region:demo.roadA},
      {key:'道路B',start:0,end:5,region:demo.roadB}],boundary:true};
    const result=scopedForecast(demo.scenario,request,{},{gradient:false});
    if(result.status==='limited') return summarizeFailure(result);
    return {mode:flip?'冻粒折回':'基准',...summarizeScoped(result),
      roadCells:{A:[...result.cone.roadCells].filter((_,i)=>i<24).reduce((a,v)=>a+v,0),
        B:[...result.cone.roadCells].slice(-24).reduce((a,v)=>a+v,0)}};
  },
};
function count(args:string[],low:number,high=low) {
  need(args.length>=low&&args.length<=high,'参数数量不符，可用 help 查阅');
}

function parseScopedSeed(raw:unknown,task:ReturnType<typeof scenario>) {
  const d=object(raw,[],['observations','deposited','boundary','ending']);
  const seed:Parameters<typeof scopedForecast>[2]={};
  if(d.observations!==undefined)
    seed.observations=vector(d.observations,'站点目标权重',task.stations.length,-1e6,1e6);
  if(d.deposited!==undefined)
    seed.deposited=vector(d.deposited,'沉积目标权重',task.initial.length,-1e6,1e6);
  if(d.ending!==undefined)
    seed.ending=vector(d.ending,'末态目标权重',task.initial.length,-1e6,1e6);
  if(d.boundary!==undefined)
    seed.boundary=list(d.boundary,'边界目标权重',task.steps.length,task.steps.length,
      (v)=>vector(v,'单步边界权重',3,-1e6,1e6));
  return seed;
}

const statusName=['uncomputed','confirmed-zero','present'];
function presentScoped(result:ScopedResult,request:ReturnType<typeof readScopeRequest>) {
  return {
    request:{boundary:request.boundary,roads:request.roads.map(r=>({key:r.key,
      window:[r.start,r.end],region:[r.region.x0,r.region.y0,r.region.x1,r.region.y1]}))},
    cone:{sourceCounts:result.cone.sourceCounts,landCounts:result.cone.landCounts,
      idle:result.cone.idle,needInitial:result.cone.needInitial.reduce((a,v)=>a+v,0)},
    deposited:[...result.deposited],airborne:[...result.airborne],
    boundary:result.boundary,boundaryTotal:result.boundaryTotal,
    steps:result.steps.map(s=>({step:s.step,active:s.active,
      depositStatus:[...s.depositStatus].map(v=>statusName[v]),
      airborneStatus:[...s.airborneStatus].map(v=>statusName[v]),
      fullyExited:s.fullyExited,sourceCells:s.sourceCells,landCells:s.landCells,
      routeEdges:s.routeEdges,boundary:s.boundary})),
    readings:result.readings,budget:result.budget,
    gradients:result.gradients?{
      initial:[...result.gradients.initial],
      injection:result.gradients.injection.map(v=>[...v]),
      fallout:result.gradients.fallout.map(v=>[...v]),
      surface:result.gradients.surface.map(v=>[...v]),
      aloft:result.gradients.aloft.map(v=>[...v]),
      humidity:result.gradients.humidity.map(v=>[...v])}:null,
    undeliverable:result.undeliverable,
  };
}

function summarizeScoped(result:ScopedResult) {
  let zero=0,present=0,uncomputed=0;
  for(const s of result.steps) for(const v of s.depositStatus) {
    if(v===STATUS_ZERO)zero++;else if(v===STATUS_PRESENT)present++;else if(v===STATUS_UNCOMPUTED)uncomputed++;
  }
  return {status:'complete',
    sourceCounts:result.cone.sourceCounts,landCounts:result.cone.landCounts,idle:result.cone.idle,
    boundaryTotal:result.boundaryTotal.map(v=>+v.toFixed(6)),
    cells:{confirmedZero:zero,present,uncomputed},
    fullyExited:result.steps.map(s=>s.fullyExited.length),
    routeEdges:result.steps.reduce((a,s)=>a+s.routeEdges,0),
    budgetPeak:result.budget.peak,strategy:result.budget.strategy,interval:result.budget.interval,
    executions:result.executions};
}

function summarizeFailure(result:ScopedFailure) {
  return {status:'limited',required:result.required,limit:result.limit,
    alternative:result.alternative??null,undeliverable:result.undeliverable};
}

export async function main(argv:string[]) {
  const [name='help',...args]=argv;
  try {
    if(name==='help') {
      console.log([
        '雨雪相态输运算子',
        'batch INPUT OUTPUT                      按优先队列处理多个预报',
        'route INPUT STEP CELL                  查看指定格的守恒输运权重',
        'source INPUT REQUEST                    定位初始及入流对结果的贡献',
        'adjoint INPUT REQUEST                   核对方向导数与转置守恒',
        'tangent INPUT DIRECTION                 计算选定输入变化的前向影响',
        'holdout INPUT REQUEST                   按空间时间隔离站点后比较拟合',
        'sample OUTPUT                           生成合成观测',
        'run INPUT OUTPUT [UPSTREAM]             计算一次及可选梯度',
        'replay RUN                              独立重算制品',
        'fit INPUT OUTPUT [RULES] [PREVIOUS]      校准参数，支持续算',
        'derivative INPUT REQUEST                比较方向导数',
        'compare INPUT CONTROLS                  比较两套参数',
        'windows INPUT REQUEST                   汇总区域时间窗',
        'regions INPUT REQUEST                   细分并定位落冰风险区',
        'ensemble INPUT REQUEST                  多个参数成员及成对比较',
        'assess INPUT REQUEST                    独立观测差异统计',
        'mosaic INPUT OUTPUT                     整合观测网格',
        'scope INPUT REQUEST [OUTPUT]            按道路范围稀疏输运并三态交付',
        'roaddemo [flip]                         两片不相交道路试算，flip 翻转冻粒方向',
      ].join('\n'));
      return 0;
    }
    need(Object.hasOwn(operators,name),'未知命令，可用 help 查阅');
    const value=await operators[name as keyof typeof operators](args);
    console.log(canonical(value));
    return !Array.isArray(value) && 'consistent' in value && value.consistent===false?2:0;
  } catch(error) {
    console.error(canonical({error:error instanceof Error?error.message:String(error)}));
    return 1;
  }
}

if(process.argv[1]&&pathToFileURL(resolve(process.argv[1])).href===import.meta.url) {
  process.exitCode=await main(process.argv.slice(2));
}
